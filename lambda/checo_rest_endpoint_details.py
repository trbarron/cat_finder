import json
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo
import boto3

# Fallback for legacy detection entries/summaries without duration_seconds
SECONDS_PER_ENTRY = 43

# How recently a detection must have occurred for the cat to count as present
PRESENCE_THRESHOLD = timedelta(minutes=3.75)

# Cache catDataRollup scans in warm Lambda containers (changes once nightly)
ROLLUP_CACHE_TTL_SECONDS = 300

CATS = ('tuni', 'checo')

# Labels meaning "no cat detected" - not work time for anyone
NO_CAT_LABELS = ('none', 'neither')

MOUNTAIN_TZ = ZoneInfo("America/Denver")
DATA_TABLE = os.environ.get('DYNAMODB_DATA_TABLE_NAME', 'catData')
ROLLUP_TABLE = os.environ.get('DYNAMODB_ROLLUP_TABLE_NAME', 'catDataRollup')

ROLLUP_PROJECTION = '#d, CatCounts, HourlyCatCounts, CatSeconds, HourlyCatSeconds, Entries'

_TABLES = None
_ROLLUP_CACHE = None


def _get_tables():
    global _TABLES
    if _TABLES is None:
        dynamodb = boto3.resource('dynamodb')
        _TABLES = (dynamodb.Table(DATA_TABLE), dynamodb.Table(ROLLUP_TABLE))
    return _TABLES


def flatten_dynamodb_item(item):
    """Flatten a DynamoDB item by removing type indicators."""
    flattened = {}
    for key, value in item.items():
        if isinstance(value, dict):
            type_key = list(value.keys())[0]
            if type_key == 'N':
                flattened[key] = Decimal(value[type_key])
            elif type_key == 'NULL' and value[type_key]:
                flattened[key] = None
            else:
                flattened[key] = value[type_key]
        else:
            flattened[key] = value
    return flattened


def parse_timestamp(timestamp_str):
    """Parse timestamp string into datetime object, handling different formats."""
    for fmt in ('%Y-%m-%d_%H-%M-%S', '%Y-%m-%d'):
        try:
            return datetime.strptime(timestamp_str, fmt)
        except ValueError:
            continue
    return None


def entry_duration_seconds(entry):
    """Return recorded duration_seconds for an entry, falling back to SECONDS_PER_ENTRY."""
    duration = entry.get('duration_seconds')
    return int(duration) if duration is not None else SECONDS_PER_ENTRY


def scan_table(table, **scan_kwargs):
    """Scan a DynamoDB table and return all items."""
    items = []
    kwargs = dict(scan_kwargs)
    while True:
        response = table.scan(**kwargs)
        items.extend(response['Items'])
        if 'LastEvaluatedKey' not in response:
            return items
        kwargs['ExclusiveStartKey'] = response['LastEvaluatedKey']


def split_rollup_items(rollup_items):
    """Separate version-2 per-day summaries from legacy raw-entry rollups."""
    summaries = [item for item in rollup_items if 'CatCounts' in item]
    legacy = [item for item in rollup_items if 'CatCounts' not in item]
    return summaries, legacy


def unpack_rollup_entries(rollup_items):
    """Unpack entries from legacy catDataRollup items."""
    unpacked_items = []
    for item in rollup_items:
        if 'Entries' in item:
            entries = item['Entries']
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict):
                        if 'M' in entry:
                            unpacked_items.append(flatten_dynamodb_item(entry['M']))
                        else:
                            unpacked_items.append(flatten_dynamodb_item(entry))
                    else:
                        print(f"Unexpected entry type: {type(entry)}")
                        print(f"Entry content: {entry}")
            else:
                print(f"Unexpected 'Entries' type: {type(entries)}")
                print(f"'Entries' content: {entries}")
        else:
            unpacked_items.append(item)
    return unpacked_items


def _load_rollups(table2, today):
    """Load catDataRollup with a short in-memory TTL cache for warm containers."""
    global _ROLLUP_CACHE
    now_mono = time.monotonic()
    if _ROLLUP_CACHE is not None:
        cached_day, cached_at, summaries, legacy_entries = _ROLLUP_CACHE
        if cached_day == today and (now_mono - cached_at) < ROLLUP_CACHE_TTL_SECONDS:
            return summaries, legacy_entries

    rollup_items = scan_table(
        table2,
        ProjectionExpression=ROLLUP_PROJECTION,
        ExpressionAttributeNames={'#d': 'Date'},
    )
    summaries, legacy_rollups = split_rollup_items(rollup_items)
    legacy_entries = unpack_rollup_entries(legacy_rollups)
    _ROLLUP_CACHE = (today, now_mono, summaries, legacy_entries)
    return summaries, legacy_entries


def work_time_hours(total_seconds):
    """Convert total work seconds to hours rounded to 2 decimals."""
    return round(total_seconds / 3600, 2)


def work_time_fine_grain(total_seconds):
    """Convert total work seconds to an H:MM:SS work time string."""
    return str(timedelta(seconds=total_seconds))


def lambda_handler(event, context):
    table1, table2 = _get_tables()

    now = datetime.now(MOUNTAIN_TZ)
    today = now.strftime('%Y-%m-%d')
    # Inclusive calendar windows: today + 6 prior days = 7 days, today + 29 = 30 days.
    seven_days_ago = (now - timedelta(days=6)).strftime('%Y-%m-%d')
    thirty_days_ago = (now - timedelta(days=29)).strftime('%Y-%m-%d')

    # Raw entries come from catData plus any legacy rollups; version-2
    # rollups are already summarised per day and are summed directly.
    summaries, legacy_entries = _load_rollups(table2, today)
    all_items = scan_table(table1) + legacy_entries

    # Work seconds per period, broken down by cat. Pre-custom-model rollup
    # data carries generic labels ("Siamese cat", "Egyptian cat", ...) that
    # can't be attributed to either cat; those land in the 'other' bucket.
    periods = ('today', 'week', 'month', 'lifetime')
    seconds = {period: defaultdict(int) for period in periods}

    # Work seconds per Mountain-Time hour over the last 30 days, per cat
    histogram_seconds = defaultdict(lambda: defaultdict(int))

    summarized_dates = set()
    for summary in summaries:
        item_date = summary['Date']
        summarized_dates.add(item_date)
        if 'CatSeconds' in summary:
            cat_secs = {k: int(v) for k, v in summary['CatSeconds'].items()}
        else:
            cat_secs = {k: int(v) * SECONDS_PER_ENTRY for k, v in summary['CatCounts'].items()}

        for cat_key, secs in cat_secs.items():
            seconds['lifetime'][cat_key] += secs
            if item_date == today:
                seconds['today'][cat_key] += secs
            if item_date >= seven_days_ago:
                seconds['week'][cat_key] += secs
            if item_date >= thirty_days_ago:
                seconds['month'][cat_key] += secs

        if item_date >= thirty_days_ago:
            if 'HourlyCatSeconds' in summary:
                for cat_key, by_hour in summary['HourlyCatSeconds'].items():
                    for hour, secs in enumerate(by_hour):
                        if secs:
                            histogram_seconds[hour][cat_key] += int(secs)
            else:
                for cat_key, by_hour in summary['HourlyCatCounts'].items():
                    for hour, count in enumerate(by_hour):
                        if count:
                            histogram_seconds[hour][cat_key] += int(count) * SECONDS_PER_ENTRY

    most_recent_cat_entry_time = None
    most_recent_cat_label = None

    for item in all_items:
        timestamp_str = item.get('Timestamp') or item.get('Date')
        if not timestamp_str:
            continue

        item_timestamp = parse_timestamp(timestamp_str)
        if not item_timestamp:
            continue

        label = item.get('label')
        if label in NO_CAT_LABELS:
            continue

        # Timestamps are written by the Pi in Mountain Time
        item_timestamp = item_timestamp.replace(tzinfo=MOUNTAIN_TZ)
        item_date = item_timestamp.strftime('%Y-%m-%d')
        # Skip raw catData rows whose date is already in a v2 summary so a
        # mid-delete cleanup window or crash can never double-count that day.
        if item_date in summarized_dates:
            continue
        cat_key = label if label in CATS else 'other'
        secs = entry_duration_seconds(item)

        seconds['lifetime'][cat_key] += secs
        if item_date == today:
            seconds['today'][cat_key] += secs
        if item_date >= seven_days_ago:
            seconds['week'][cat_key] += secs
        if item_date >= thirty_days_ago:
            seconds['month'][cat_key] += secs
            histogram_seconds[item_timestamp.hour][cat_key] += secs

        if label in CATS and (not most_recent_cat_entry_time or item_timestamp > most_recent_cat_entry_time):
            most_recent_cat_entry_time = item_timestamp
            most_recent_cat_label = label

    def period_total(period):
        return sum(seconds[period].values())

    is_present = False
    cat = None
    if most_recent_cat_entry_time:
        is_present = (now - most_recent_cat_entry_time) <= PRESENCE_THRESHOLD
        if is_present:
            cat = most_recent_cat_label.capitalize()

    per_cat_work_time = {
        cat_name: {
            "today": work_time_fine_grain(seconds['today'][cat_name]),
            "last_week_hours": work_time_hours(seconds['week'][cat_name]),
            "thirty_days_hours": work_time_hours(seconds['month'][cat_name]),
            "lifetime_hours": work_time_hours(seconds['lifetime'][cat_name]),
        }
        for cat_name in (*CATS, 'other')
    }

    # Histogram for Recharts: minutes of work per Mountain-Time hour (0-23)
    # over the last 30 days, with a per-cat split for stacked charts.
    histogram_for_recharts = [
        {
            "hour": hour,
            "count": round(sum(by_cat.values()) / 60, 2),
            "tuni": round(by_cat['tuni'] / 60, 2),
            "checo": round(by_cat['checo'] / 60, 2),
            "other": round(by_cat['other'] / 60, 2),
        }
        for hour, by_cat in sorted(histogram_seconds.items())
    ]

    response_body = {
        "today_work_time": work_time_fine_grain(period_total('today')),
        "last_week_work_time": work_time_hours(period_total('week')),
        "thirty_days_work_time": work_time_hours(period_total('month')),
        "lifetime_work_time": work_time_hours(period_total('lifetime')),
        "is_present": is_present,
        "cat": cat,
        "per_cat_work_time": per_cat_work_time,
        "work_time_histogram": histogram_for_recharts,
    }

    return {
        'statusCode': 200,
        'body': json.dumps(response_body),
        'isBase64Encoded': False,
    }
