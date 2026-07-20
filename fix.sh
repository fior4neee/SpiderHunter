#!/bin/sh
find /home/fiorane/SpiderHunter -name "bigquery_credential.json" -exec cp /mnt/c/SpiderHunter/Spider2/methods/spider-agent-lite/bigquery_credential.json {} \;
echo "Done replacing credentials!"
