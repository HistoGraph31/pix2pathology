#!/bin/bash

# ./post_proc_agent.sh /path/to/slides /path/to/output nr_worker
if [ "$#" -ne 3 ]; then
    echo "Illegal number of parameters"
    exit 2
fi


PATH_SLIDES="$1"
PATH_OUT="$2"
NR_WORKER="$3"

while :
do
    python preprocess/hover_postprocess.py "$PATH_SLIDES" "$PATH_OUT" --nr_post_proc_workers "$NR_WORKER"
    sleep 300
done

