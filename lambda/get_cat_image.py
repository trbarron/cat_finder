import base64
import json
import os
import re
import urllib.parse
from datetime import datetime
import boto3
from botocore.exceptions import ClientError

TIMESTAMP_RE = re.compile(r'/(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})_')
URL_TABLE = os.environ.get('DYNAMODB_URL_TABLE_NAME', 'catImageURL')

_CLIENTS = None


def _get_clients():
    global _CLIENTS
    if _CLIENTS is None:
        dynamodb = boto3.resource('dynamodb')
        _CLIENTS = (dynamodb.Table(URL_TABLE), boto3.client('s3'))
    return _CLIENTS


def parse_timestamp(url):
    match = TIMESTAMP_RE.search(url)
    if match:
        timestamp = datetime.strptime(match.group(1), '%Y-%m-%d_%H-%M-%S')
        return timestamp.strftime("%B %d, %Y at %I:%M:%S %p")
    return None


def lambda_handler(event, context):
    table, s3 = _get_clients()
    try:
        response = table.get_item(Key={'URL': 'url'})
    except ClientError as e:
        return {
            'statusCode': 500,
            'body': json.dumps(f"Error retrieving URL from DynamoDB: {e.response['Error']['Message']}"),
        }

    if 'Item' not in response:
        return {
            'statusCode': 404,
            'body': json.dumps("No URL found in the DynamoDB table"),
        }

    s3_url = response['Item'].get('URL_value')
    if not s3_url:
        return {
            'statusCode': 404,
            'body': json.dumps("URL field is empty in the DynamoDB table"),
        }

    timestamp = parse_timestamp(s3_url)

    parsed_url = urllib.parse.urlparse(s3_url)
    bucket_name = parsed_url.netloc.split('.')[0]
    object_key = parsed_url.path.lstrip('/')

    try:
        response = s3.get_object(Bucket=bucket_name, Key=object_key)
        image_content = response['Body'].read()
        image_base64 = base64.b64encode(image_content).decode('utf-8')

        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
            },
            'body': json.dumps({
                'image': image_base64,
                'contentType': response['ContentType'],
                'timestamp': timestamp,
            }),
            'isBase64Encoded': False,
        }
    except ClientError as e:
        return {
            'statusCode': 500,
            'body': json.dumps(f"Error retrieving image from S3: {e.response['Error']['Message']}"),
        }
