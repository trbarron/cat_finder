import base64
import io
import json
import os
import sys
import unittest
from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from botocore.exceptions import ClientError
from hypothesis import given, settings, strategies as st

sys.path.insert(0, os.path.dirname(__file__))

import checo_cleanup_db as cleanup
import checo_rest_endpoint as summary_endpoint
import checo_rest_endpoint_details as details
import get_cat_image as cat_image


def entry(timestamp, label, duration_seconds=None):
    row = {
        'Date': timestamp[:10],
        'Timestamp': timestamp,
        'label': label,
        'confidence': 99,
        'image_name': f'{timestamp}_x.jpg',
    }
    if duration_seconds is not None:
        row['duration_seconds'] = duration_seconds
    return row


class FakeTable:
    """In-memory DynamoDB table: paginated scan/query, put/get, batch deletes."""

    def __init__(self, key_names, page_size=2):
        self.key_names = key_names
        self.items = {}
        self.page_size = page_size
        self.fail_put_for = None
        self.scan_count = 0

    def key(self, item):
        return tuple(item[k] for k in self.key_names)

    def scan(self, FilterExpression=None, ExclusiveStartKey=None, **kwargs):
        self.scan_count += 1
        rows = sorted(self.items.values(), key=self.key)
        if FilterExpression is not None:
            _, cutoff = FilterExpression._values
            rows = [r for r in rows if r['Date'] < cutoff]
        start = ExclusiveStartKey or 0
        response = {'Items': rows[start:start + self.page_size]}
        if start + self.page_size < len(rows):
            response['LastEvaluatedKey'] = start + self.page_size
        return response

    def query(self, KeyConditionExpression=None, ExclusiveStartKey=None, **kwargs):
        rows = sorted(self.items.values(), key=self.key)
        if KeyConditionExpression is not None:
            _, target = KeyConditionExpression._values
            rows = [r for r in rows if r['Date'] == target]
        start = ExclusiveStartKey or 0
        response = {'Items': rows[start:start + self.page_size]}
        if start + self.page_size < len(rows):
            response['LastEvaluatedKey'] = start + self.page_size
        return response

    def get_item(self, Key):
        item = self.items.get(self.key(Key))
        return {'Item': item} if item is not None else {}

    def put_item(self, Item):
        if self.fail_put_for is not None and Item.get('Date') == self.fail_put_for:
            raise RuntimeError('simulated write failure')
        self.items[self.key(Item)] = Item

    def batch_writer(self):
        table = self

        class Batch:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def delete_item(self, Key):
                table.items.pop(table.key(Key), None)

        return Batch()


class FakeS3:
    def __init__(self):
        self.objects = {}

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise ClientError({'Error': {'Code': 'NoSuchKey', 'Message': 'Not found'}}, 'GetObject')
        body = self.objects[(Bucket, Key)]
        return {'Body': io.BytesIO(body), 'ContentType': 'image/jpeg'}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[(Bucket, Key)] = Body

    def archived(self, date):
        body = self.objects[(cleanup.ARCHIVE_BUCKET, cleanup.archive_key(date))]
        return json.loads(body)['Entries']


class TestBuildSummary(unittest.TestCase):
    def test_counts_and_seconds_by_cat_and_hour(self):
        summary = cleanup.build_summary('2026-09-30', [
            entry('2026-09-30_10-00-00', 'tuni', duration_seconds=41),
            entry('2026-09-30_10-30-00', 'tuni', duration_seconds=50),
            entry('2026-09-30_14-00-00', 'checo'),  # legacy fallback: 43s
            entry('2026-09-30_15-00-00', 'Egyptian cat'),
            entry('2026-09-30_16-00-00', None),
            entry('2026-09-30_17-00-00', 'none', duration_seconds=41),
            entry('2026-09-30_18-00-00', 'neither', duration_seconds=41),
        ])
        self.assertEqual(summary['Version'], 2)
        self.assertEqual(summary['TotalEntries'], 7)
        self.assertEqual(summary['CatCounts'], {'tuni': 2, 'checo': 1, 'other': 2})
        self.assertEqual(summary['CatSeconds'], {'tuni': 91, 'checo': 43, 'other': 86})
        self.assertEqual(summary['HourlyCatCounts']['tuni'][10], 2)
        self.assertEqual(summary['HourlyCatSeconds']['tuni'][10], 91)
        self.assertEqual(summary['HourlyCatSeconds']['checo'][14], 43)
        self.assertEqual(summary['HourlyCatSeconds']['other'][15], 43)
        self.assertEqual(summary['HourlyCatSeconds']['other'][16], 43)
        self.assertEqual(summary['ArchiveKey'], 'catdata-archive/2026/2026-09-30.json')

    def test_skips_unparseable_timestamps(self):
        summary = cleanup.build_summary('2026-09-30', [
            {'Date': '', 'Timestamp': 'garbage', 'label': 'tuni'}])
        self.assertEqual(summary['CatCounts'], {'tuni': 0, 'checo': 0, 'other': 0})
        self.assertEqual(summary['CatSeconds'], {'tuni': 0, 'checo': 0, 'other': 0})

    def test_summary_is_small(self):
        busy_day = [entry(f'2026-09-30_{h:02d}-{m:02d}-00', 'tuni', duration_seconds=41)
                    for h in range(24) for m in range(60)]
        size = len(json.dumps(cleanup.build_summary('2026-09-30', busy_day)))
        self.assertLess(size, 4096)


class TestRollUp(unittest.TestCase):
    def setUp(self):
        self.source = FakeTable(('Date', 'Timestamp'))
        self.summary = FakeTable(('Date',))
        self.s3 = FakeS3()
        self.now = datetime.now(ZoneInfo('America/Denver'))
        self.old = (self.now - timedelta(days=3)).strftime('%Y-%m-%d')
        self.older = (self.now - timedelta(days=4)).strftime('%Y-%m-%d')
        self.yesterday = (self.now - timedelta(days=1)).strftime('%Y-%m-%d')
        self.today = self.now.strftime('%Y-%m-%d')
        for row in (entry(f'{self.older}_09-00-00', 'tuni', 41), entry(f'{self.older}_09-01-00', 'checo', 42),
                    entry(f'{self.old}_11-00-00', 'checo', 41), entry(f'{self.old}_11-01-00', 'none'),
                    entry(f'{self.old}_11-02-00', 'tuni', 55), entry(f'{self.yesterday}_20-00-00', 'checo', 41),
                    entry(f'{self.today}_08-00-00', 'tuni', 41)):
            self.source.put_item(row)

    def run_handler(self):
        cleanup._CLIENTS = None
        resources = MagicMock()
        resources.Table.side_effect = lambda name: self.source if name == 'catData' else self.summary
        with patch.object(cleanup.boto3, 'resource', return_value=resources), \
                patch.object(cleanup.boto3, 'client', return_value=self.s3):
            return cleanup.lambda_handler({}, None)

    def test_rolls_up_old_days_and_keeps_mountain_yesterday_and_today(self):
        self.run_handler()
        self.assertEqual(sorted(k[0] for k in self.source.items), [self.yesterday, self.today])
        self.assertEqual(self.summary.items[(self.older,)]['CatCounts'], {'tuni': 1, 'checo': 1, 'other': 0})
        self.assertEqual(self.summary.items[(self.older,)]['CatSeconds'], {'tuni': 41, 'checo': 42, 'other': 0})
        self.assertEqual(self.summary.items[(self.old,)]['CatSeconds'], {'tuni': 55, 'checo': 41, 'other': 0})
        self.assertEqual(len(self.s3.archived(self.old)), 3)

    def test_failed_day_keeps_its_rows(self):
        self.summary.fail_put_for = self.old
        with self.assertRaises(RuntimeError):
            self.run_handler()
        self.assertIn((self.older,), self.summary.items)
        self.assertEqual(sum(1 for k in self.source.items if k[0] == self.old), 3)
        self.summary.fail_put_for = None
        self.run_handler()
        self.assertEqual(self.summary.items[(self.old,)]['TotalEntries'], 3)
        self.assertEqual(len(self.s3.archived(self.old)), 3)

    def test_late_rows_merge_into_existing_day(self):
        self.run_handler()
        self.source.put_item(entry(f'{self.old}_12-00-00', 'tuni', 45))
        self.run_handler()
        rolled = self.summary.items[(self.old,)]
        self.assertEqual(rolled['TotalEntries'], 4)
        self.assertEqual(rolled['CatCounts'], {'tuni': 2, 'checo': 1, 'other': 0})
        self.assertEqual(rolled['CatSeconds'], {'tuni': 100, 'checo': 41, 'other': 0})
        self.assertEqual(len(self.s3.archived(self.old)), 4)

    def test_rerun_is_a_no_op(self):
        self.run_handler()
        first = dict(self.summary.items)
        self.run_handler()
        self.assertEqual(self.summary.items, first)


class TestSummaryEndpoint(unittest.TestCase):
    def test_sums_dynamic_and_legacy_durations_and_presence(self):
        mt = ZoneInfo('America/Denver')
        now = datetime(2026, 12, 21, 15, 0, 0, tzinfo=mt)
        today = now.strftime('%Y-%m-%d')

        table = FakeTable(('Date', 'Timestamp'), page_size=2)
        table.put_item(entry(f'{today}_14-00-00', 'tuni', Decimal('41')))
        table.put_item(entry(f'{today}_14-01-00', 'tuni'))  # legacy fallback 43s
        table.put_item(entry(f'{today}_14-58-00', 'checo', Decimal('50')))
        table.put_item(entry(f'{today}_14-59-00', 'none', Decimal('41')))

        summary_endpoint._TABLE = None
        resources = MagicMock()
        resources.Table.return_value = table
        with patch.object(summary_endpoint.boto3, 'resource', return_value=resources), \
                patch.object(summary_endpoint, 'datetime') as mock_dt:
            mock_dt.now.return_value = now
            mock_dt.strptime.side_effect = datetime.strptime
            response = summary_endpoint.lambda_handler({}, None)

        body = json.loads(response['body'])
        self.assertEqual(response['statusCode'], 200)
        self.assertEqual(body['tuni_time'], '0:01:24')    # 41 + 43 = 84s
        self.assertEqual(body['checo_time'], '0:00:50')   # 50s
        self.assertEqual(body['work_time'], '0:02:14')    # 134s
        self.assertTrue(body['is_present'])
        self.assertEqual(body['cat'], 'Checo')


class TestDetailsEndpoint(unittest.TestCase):
    """The details response is identical whether old days are raw or summarised."""

    def response_for(self, rollup_items, raw_items, reset_cache=True):
        details._TABLES = None
        if reset_cache:
            details._ROLLUP_CACHE = None
        tables = {'catData': FakeTable(('Date', 'Timestamp'), page_size=100),
                  'catDataRollup': FakeTable(('Date',), page_size=100)}
        for row in raw_items:
            tables['catData'].put_item(row)
        for item in rollup_items:
            tables['catDataRollup'].put_item(item)
        resources = MagicMock()
        resources.Table.side_effect = tables.get
        with patch.object(details.boto3, 'resource', return_value=resources):
            return json.loads(details.lambda_handler({}, None)['body']), tables

    def test_summaries_match_legacy_rollups_with_dynamic_durations(self):
        now = datetime.now(ZoneInfo('America/Denver'))
        days = [(now - timedelta(days=n)).strftime('%Y-%m-%d') for n in (2, 5, 20, 45)]
        by_day = {day: [entry(f'{day}_{h:02d}-{m:02d}-00', label, dur)
                        for h, m, label, dur in ((9, 0, 'tuni', 41), (9, 5, 'checo', 55),
                                                 (13, 0, 'Siamese cat', None),
                                                 (13, 1, 'none', 41), (22, 59, 'tuni', 40))]
                  for day in days}
        today_rows = [entry(f"{now.strftime('%Y-%m-%d')}_00-00-01", 'checo', 41)]

        legacy = [{'Date': d, 'TotalEntries': len(e), 'Entries': e} for d, e in by_day.items()]
        summarised = [cleanup.build_summary(d, e) for d, e in by_day.items()]

        r_legacy, _ = self.response_for(legacy, today_rows)
        r_sum, _ = self.response_for(summarised, today_rows)
        self.assertEqual(r_legacy, r_sum)

    def test_v2_summary_without_cat_seconds_falls_back_to_43s(self):
        now = datetime.now(ZoneInfo('America/Denver'))
        day = (now - timedelta(days=2)).strftime('%Y-%m-%d')
        old_v2 = {
            'Date': day,
            'Version': 2,
            'TotalEntries': 10,
            'CatCounts': {'tuni': 10, 'checo': 0, 'other': 0},
            'HourlyCatCounts': {'tuni': [0] * 10 + [10] + [0] * 13, 'checo': [0] * 24, 'other': [0] * 24},
        }
        body, _ = self.response_for([old_v2], [])
        self.assertEqual(body['last_week_work_time'], round(10 * 43 / 3600, 2))
        self.assertEqual(body['work_time_histogram'], [
            {'hour': 10, 'count': round(10 * 43 / 60, 2), 'tuni': round(10 * 43 / 60, 2), 'checo': 0.0, 'other': 0.0}
        ])

    def test_warm_container_caches_rollup_scan(self):
        now = datetime.now(ZoneInfo('America/Denver'))
        day = (now - timedelta(days=2)).strftime('%Y-%m-%d')
        summarised = [cleanup.build_summary(day, [entry(f'{day}_10-00-00', 'tuni', 41)])]

        details._TABLES = None
        details._ROLLUP_CACHE = None
        tables = {'catData': FakeTable(('Date', 'Timestamp'), page_size=100),
                  'catDataRollup': FakeTable(('Date',), page_size=100)}
        tables['catDataRollup'].put_item(summarised[0])
        resources = MagicMock()
        resources.Table.side_effect = tables.get
        with patch.object(details.boto3, 'resource', return_value=resources):
            details.lambda_handler({}, None)
            details.lambda_handler({}, None)
        self.assertEqual(tables['catDataRollup'].scan_count, 1)
        self.assertEqual(tables['catData'].scan_count, 2)

    def test_seven_day_window_is_exactly_seven_calendar_days(self):
        mt = ZoneInfo('America/Denver')
        now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=mt)
        day_6_ago = (now - timedelta(days=6)).strftime('%Y-%m-%d')
        day_7_ago = (now - timedelta(days=7)).strftime('%Y-%m-%d')
        summaries = [
            cleanup.build_summary(day_6_ago, [entry(f'{day_6_ago}_10-00-00', 'tuni', 3600)]),
            cleanup.build_summary(day_7_ago, [entry(f'{day_7_ago}_10-00-00', 'tuni', 3600)]),
        ]

        details._TABLES = None
        details._ROLLUP_CACHE = None
        tables = {'catData': FakeTable(('Date', 'Timestamp'), page_size=100),
                  'catDataRollup': FakeTable(('Date',), page_size=100)}
        for s in summaries:
            tables['catDataRollup'].put_item(s)
        resources = MagicMock()
        resources.Table.side_effect = tables.get
        with patch.object(details.boto3, 'resource', return_value=resources), \
                patch.object(details, 'datetime') as mock_dt:
            mock_dt.now.return_value = now
            body = json.loads(details.lambda_handler({}, None)['body'])
        self.assertEqual(body['last_week_work_time'], 1.0)
        self.assertEqual(body['thirty_days_work_time'], 2.0)

    def test_mid_cleanup_overlap_does_not_double_count(self):
        """TLA+ RollupProtocol invariant: raw rows for a summarized date must not double-count."""
        now = datetime.now(ZoneInfo('America/Denver'))
        day = (now - timedelta(days=2)).strftime('%Y-%m-%d')
        raw_rows = [
            entry(f'{day}_10-00-00', 'checo', 3600),
            entry(f'{day}_11-00-00', 'tuni', 3600),
        ]
        summary = cleanup.build_summary(day, raw_rows)
        # Simulate crash between put_item(summary) and batch_delete(catData): both exist!
        body, _ = self.response_for([summary], raw_rows)
        self.assertEqual(body['last_week_work_time'], 2.0)
        self.assertEqual(body['per_cat_work_time']['checo']['last_week_hours'], 1.0)
        self.assertEqual(body['per_cat_work_time']['tuni']['last_week_hours'], 1.0)


class TestRollupProperties(unittest.TestCase):
    @settings(max_examples=40, deadline=None)
    @given(
        entries_spec=st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=23),
                st.integers(min_value=0, max_value=59),
                st.integers(min_value=0, max_value=59),
                st.sampled_from(['tuni', 'checo', 'none', 'neither', 'Siamese cat']),
                st.one_of(st.none(), st.integers(min_value=1, max_value=120)),
            ),
            max_size=25,
        )
    )
    def test_build_summary_matches_raw_aggregation_for_all_mixtures(self, entries_spec):
        day = '2026-12-10'
        rows = [
            entry(f'{day}_{h:02d}-{m:02d}-{s:02d}', lbl, dur)
            for h, m, s, lbl, dur in entries_spec
        ]
        summary = cleanup.build_summary(day, rows)

        expected = {'tuni': 0, 'checo': 0, 'other': 0}
        for r in rows:
            if r['label'] in ('none', 'neither'):
                continue
            k = r['label'] if r['label'] in ('tuni', 'checo') else 'other'
            expected[k] += r.get('duration_seconds', cleanup.SECONDS_PER_ENTRY)

        self.assertEqual(summary['CatSeconds'], expected)
        for cat in ('tuni', 'checo', 'other'):
            self.assertEqual(sum(summary['HourlyCatSeconds'][cat]), expected[cat])

    @settings(max_examples=25, deadline=None)
    @given(
        batch_a=st.lists(st.integers(min_value=0, max_value=15), max_size=10),
        batch_b=st.lists(st.integers(min_value=0, max_value=15), max_size=10),
    )
    def test_merge_into_archive_is_commutative_and_idempotent(self, batch_a, batch_b):
        day = '2026-12-10'
        rows_a = [entry(f'{day}_10-00-{s:02d}', 'checo', 41) for s in batch_a]
        rows_b = [entry(f'{day}_10-00-{s:02d}', 'checo', 41) for s in batch_b]

        s3_ab = FakeS3()
        cleanup.merge_into_archive(s3_ab, day, rows_a)
        res_ab = cleanup.merge_into_archive(s3_ab, day, rows_b)
        res_aba = cleanup.merge_into_archive(s3_ab, day, rows_a)  # idempotent

        s3_ba = FakeS3()
        cleanup.merge_into_archive(s3_ba, day, rows_b)
        res_ba = cleanup.merge_into_archive(s3_ba, day, rows_a)

        self.assertEqual(res_ab, res_ba)
        self.assertEqual(res_ab, res_aba)


class TestGetCatImage(unittest.TestCase):
    def test_returns_json_with_base64_image_and_timestamp(self):
        table = FakeTable(('URL',))
        table.put_item({
            'URL': 'url',
            'URL_value': 'https://catbucketimages.s3.amazonaws.com/2026-12-21_15-30-05_abc.jpg',
        })
        s3 = FakeS3()
        s3.put_object('catbucketimages', '2026-12-21_15-30-05_abc.jpg', b'jpeg-bytes', 'image/jpeg')

        cat_image._CLIENTS = None
        resources = MagicMock()
        resources.Table.return_value = table
        with patch.object(cat_image.boto3, 'resource', return_value=resources), \
                patch.object(cat_image.boto3, 'client', return_value=s3):
            res = cat_image.lambda_handler({}, None)

        self.assertEqual(res['statusCode'], 200)
        self.assertEqual(res['headers']['Content-Type'], 'application/json')
        self.assertIs(res['isBase64Encoded'], False)
        body = json.loads(res['body'])
        self.assertEqual(body['image'], base64.b64encode(b'jpeg-bytes').decode('utf-8'))
        self.assertEqual(body['contentType'], 'image/jpeg')
        self.assertEqual(body['timestamp'], 'December 21, 2026 at 03:30:05 PM')

    def test_missing_url_returns_404(self):
        table = FakeTable(('URL',))
        cat_image._CLIENTS = None
        resources = MagicMock()
        resources.Table.return_value = table
        with patch.object(cat_image.boto3, 'resource', return_value=resources), \
                patch.object(cat_image.boto3, 'client', return_value=FakeS3()):
            res = cat_image.lambda_handler({}, None)
        self.assertEqual(res['statusCode'], 404)


if __name__ == '__main__':
    unittest.main()
