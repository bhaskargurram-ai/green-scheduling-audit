#!/usr/bin/env bash
# Downloads all public inputs into ./data (about 1.5 GB). Nothing here is redistributed by this repository.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data/grid data/traces
PUDL=https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/nightly
for f in core_eia930__hourly_net_generation_by_energy_source core_eia930__hourly_operations; do
  curl -L -o data/grid/$f.parquet $PUDL/$f.parquet
done
# Helios (SenseTime) traces
git clone --depth 1 https://github.com/S-Lab-System-Group/HeliosData data/traces/HeliosData
mkdir -p data/traces/helios && unzip -q -o data/traces/HeliosData/data.zip -d data/traces/helios
# Alibaba spot-GPU trace (2026)
git clone --depth 1 --filter=blob:none --sparse https://github.com/alibaba/clusterdata data/traces/clusterdata
git -C data/traces/clusterdata sparse-checkout set cluster-trace-v2026-spot-gpu
# MIT SuperCloud (CC BY-NC-ND 4.0) Slurm log
mkdir -p data/traces/supercloud
curl -L -o data/traces/supercloud/slurm-log.csv \
  https://mit-supercloud-dataset.s3.amazonaws.com/datacenter-challenge/202201/slurm-log.csv
