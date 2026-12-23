#!/bin/sh
# Download the Amazon Shopping Queries (ESCI) files into data/raw and verify them.
# Safe to run again: finished files are skipped, broken downloads resume.
set -e
BASE=https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset
mkdir -p data/raw

get() {
  file=data/raw/$1.parquet
  if [ -f "$file" ] && echo "$2  $file" | shasum -a 256 -c - >/dev/null 2>&1; then
    echo "$file already downloaded"
    return
  fi
  curl -fL --retry 5 -C - -o "$file" "$BASE/shopping_queries_dataset_$1.parquet"
  echo "$2  $file" | shasum -a 256 -c -
}

get examples 4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a
get products 25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265
