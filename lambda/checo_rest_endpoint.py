import json
import logging
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import boto3
from boto3.dynamodb.conditions import Key

logger = logging.getLogger()
logger.setLevel(logging.WARNING)

# Fallback for legacy detection entries that don't record duration_seconds
SECONDS_PER_ENTRY = 43

# How recently a detection must have occurred for the cat to count as present
PRESENCE_THRESHOLD = timedelta(minutes=3.75)

MOUNTAIN_TZ = ZoneInfo("America/Denver")
DATA_TABLE = os.environ.get('DYNAMODB_DATA_TABLE_NAME', 'catData')

_TABLE = None


def _get_table():
    global _TABLE
    if _TABLE is None:
        dynamodb = boto3.resource('dynamodb')
        _TABLE = dynamodb.Table(DATA_TABLE)
    return _TABLE


def entry_duration_seconds(entry):
    """Return recorded duration_seconds for an entry, falling back to SECONDS_PER_ENTRY."""
    duration = entry.get('duration_seconds')
    return int(duration) if duration is not None else SECONDS_PER_ENTRY


def query_todays_entries(today, table=None):
    """Query today's entries (Timestamp, label, and duration_seconds), following pagination."""
    if table is None:
        table = _get_table()
    entries = []
    kwargs = {
        'KeyConditionExpression': Key('Date').eq(today),
        'ProjectionExpression': '#ts, #lbl, #dur',
        'ExpressionAttributeNames': {
            '#ts': 'Timestamp',
            '#lbl': 'label',
            '#dur': 'duration_seconds',
        },
    }
    while True:
        response = table.query(**kwargs)
        entries.extend(response['Items'])
        if 'LastEvaluatedKey' not in response:
            return entries
        kwargs['ExclusiveStartKey'] = response['LastEvaluatedKey']


def lambda_handler(event, context):
    now = datetime.now(MOUNTAIN_TZ)
    today = now.strftime('%Y-%m-%d')

    entries = query_todays_entries(today)

    # Sum duration per cat explicitly. The Pi also writes label "none" entries
    # (dark image + button press); those are not work time for either cat.
    tuni_seconds = 0
    checo_seconds = 0
    most_recent_ts = None
    most_recent_label = None

    for entry in entries:
        label = entry.get('label')
        if label == 'tuni':
            tuni_seconds += entry_duration_seconds(entry)
        elif label == 'checo':
            checo_seconds += entry_duration_seconds(entry)
        else:
            continue
        ts = entry['Timestamp']
        if most_recent_ts is None or ts > most_recent_ts:
            most_recent_ts = ts
            most_recent_label = label

    work_time_tuni = str(timedelta(seconds=tuni_seconds))
    work_time_checo = str(timedelta(seconds=checo_seconds))
    total_work_time = str(timedelta(seconds=tuni_seconds + checo_seconds))

    is_present = False
    cat = None
    if most_recent_ts is not None:
        most_recent_time = datetime.strptime(most_recent_ts, '%Y-%m-%d_%H-%M-%S').replace(tzinfo=MOUNTAIN_TZ)
        is_present = (now - most_recent_time) <= PRESENCE_THRESHOLD
        if is_present:
            cat = "Tuni" if most_recent_label == 'tuni' else "Checo"

    response_body = {
        "work_time": total_work_time,
        "is_present": is_present,
        "tuni_time": work_time_tuni,
        "checo_time": work_time_checo,
        "cat": cat,
    }

    return {
        'statusCode': 200,
        'body': json.dumps(response_body),
        'isBase64Encoded': False,
    }
