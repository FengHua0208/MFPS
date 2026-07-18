#!/bin/bash

CONFIGPATH='./configs/mfps/mfps_pvt_cuhk.py'
MODELPATH='work_dirs/cuhk/latestpvt.pth'
OUTPATH='work_dirs/cuhk_results.pkl'

CUDA_VISIBLE_DEVICES=0 python ./tools/test.py ${CONFIGPATH} ${MODELPATH}  --eval bbox --out ${OUTPATH}
# echo '------------------------'
CUDA_VISIBLE_DEVICES=0 python ./tools/test_results_cuhk.py ${OUTPATH}
echo 'cbgm------------------------'
CUDA_VISIBLE_DEVICES=0 python ./tools/test_results_cuhk_cbgm.py ${OUTPATH}

