import json
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import boto3
from boto3.dynamodb.conditions import Key

logger = logging.getLogger()
logger.setLevel(logging.WARNING)

# Each detection entry represents ~43 seconds of work
SECONDS_PER_ENTRY = 43

# How recently a detection must have occurred for the cat to count as present
PRESENCE_THRESHOLD = timedelta(minutes=3.75)

MOUNTAIN_TZ = ZoneInfo("America/Denver")

dynamodb = boto3.resource('dynamodb')
table = dynamodb.Table('catData')


def query_todays_entries(today):
    """Query today's entries (Timestamp and label only), following pagination."""
    entries = []
    kwargs = {
        'KeyConditionExpression': Key('Date').eq(today),
        'ProjectionExpression': '#ts, #lbl',
        'ExpressionAttributeNames': {'#ts': 'Timestamp', '#lbl': 'label'},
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

    # Count each cat explicitly. The Pi also writes label "none" entries
    # (dark image + button press); those are not work time for either cat.
    tuni_entries = 0
    checo_entries = 0
    most_recent_ts = None
    most_recent_label = None

    for entry in entries:
        label = entry.get('label')
        if label == 'tuni':
            tuni_entries += 1
        elif label == 'checo':
            checo_entries += 1
        else:
            continue
        ts = entry['Timestamp']
        if most_recent_ts is None or ts > most_recent_ts:
            most_recent_ts = ts
            most_recent_label = label

    cat_entries = tuni_entries + checo_entries
    work_time_tuni = str(timedelta(seconds=tuni_entries * SECONDS_PER_ENTRY))
    work_time_checo = str(timedelta(seconds=checo_entries * SECONDS_PER_ENTRY))
    total_work_time = str(timedelta(seconds=cat_entries * SECONDS_PER_ENTRY))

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
