#!/usr/bin/env bash
#
# Package and deploy Cat Finder Lambda functions to AWS.
# Each function runs with handler lambda_function.lambda_handler on python3.12 (arm64).
#
# Usage:
#   ./lambda/deploy.sh --profile <aws-profile> [--region us-west-2] [--dry-run] [function...]
#
# Examples:
#   ./lambda/deploy.sh --profile admin --dry-run
#   ./lambda/deploy.sh --profile admin
#   ./lambda/deploy.sh --profile admin checoRestEndpoint checoRestEndpointDetails

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REGION="us-west-2"
PROFILE=""
DRY_RUN=false
TARGETS=()

declare -A FUNC_FILES=(
    [checoRestEndpoint]="checo_rest_endpoint.py"
    [checoRestEndpointDetails]="checo_rest_endpoint_details.py"
    [getCatImage]="get_cat_image.py"
    [ChecoCleanUpDB]="checo_cleanup_db.py"
)
ALL_FUNCS=(checoRestEndpoint checoRestEndpointDetails getCatImage ChecoCleanUpDB)

while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)
            PROFILE="$2"
            shift 2
            ;;
        --region)
            REGION="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            sed -n '2,14p' "$0"
            exit 0
            ;;
        *)
            TARGETS+=("$1")
            shift
            ;;
    esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
    TARGETS=("${ALL_FUNCS[@]}")
fi

AWS_ARGS=(--region "$REGION")
if [[ -n "$PROFILE" ]]; then
    AWS_ARGS+=(--profile "$PROFILE")
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

for fn in "${TARGETS[@]}"; do
    src_name="${FUNC_FILES[$fn]:-}"
    if [[ -z "$src_name" ]]; then
        echo "Unknown Lambda function: $fn" >&2
        echo "Valid targets: ${ALL_FUNCS[*]}" >&2
        exit 1
    fi

    src_path="$SCRIPT_DIR/$src_name"
    zip_path="$TMP_DIR/$fn.zip"

    python3 -c '
import sys, zipfile
src, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(src, arcname="lambda_function.py")
' "$src_path" "$zip_path"

    if $DRY_RUN; then
        echo "[dry-run] aws ${AWS_ARGS[*]} lambda update-function-code --function-name $fn --zip-file fileb://$zip_path (from $src_name)"
    else
        echo "Deploying $src_name -> $fn ($REGION)..."
        aws "${AWS_ARGS[@]}" lambda update-function-code \
            --function-name "$fn" \
            --zip-file "fileb://$zip_path" \
            --query '{FunctionName:FunctionName,LastModified:LastModified,CodeSha256:CodeSha256}' \
            --output table
    fi
done
