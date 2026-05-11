import os
import boto3
from botocore.exceptions import NoCredentialsError
from dotenv import load_dotenv

load_dotenv()

# AWS Configuration (To be filled by user later)
AWS_ACCESS_KEY = os.getenv('AWS_ACCESS_KEY_ID')
AWS_SECRET_KEY = os.getenv('AWS_SECRET_ACCESS_KEY')
S3_BUCKET_NAME = os.getenv('S3_BUCKET_NAME', 'parkinsons-detection-audio')

def upload_to_s3(local_file, s3_file_name=None):
    """
    Uploads a file to an S3 bucket.
    If credentials are missing, it gracefully skips and logs the intent.
    """
    if not s3_file_name:
        s3_file_name = os.path.basename(local_file)

    # 1. Check for credentials
    if not AWS_ACCESS_KEY or not AWS_SECRET_KEY:
        print(f"☁️ [Cloud Simulation] AWS Credentials not set. Simulation: Uploading {local_file} to S3 bucket '{S3_BUCKET_NAME}'...")
        return True # Return success for demo purposes

    # 2. Real Upload
    s3 = boto3.client('s3', aws_access_key_id=AWS_ACCESS_KEY,
                      aws_secret_access_key=AWS_SECRET_KEY)

    try:
        s3.upload_file(local_file, S3_BUCKET_NAME, s3_file_name)
        print(f"✅ [Cloud Sync] Successfully uploaded {local_file} to S3.")
        return True
    except FileNotFoundError:
        print(f"❌ [Cloud Error] The file {local_file} was not found.")
        return False
    except NoCredentialsError:
        print("❌ [Cloud Error] AWS Credentials not available.")
        return False
    except Exception as e:
        print(f"❌ [Cloud Error] AWS Sync failed: {e}")
        return False
