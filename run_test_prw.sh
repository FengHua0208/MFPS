#!/bin/bash

CONFIGPATH='./configs/mfps/mfps_r50_prw.py'
MODELPATH='work_dirs/mfps_r50_prw/latest.pth'
OUTPATH='work_dirs/prw_results.pkl'
echo $TESTPATH $TESTNAME


CUDA_VISIBLE_DEVICES=5 python ./tools/test.py ${CONFIGPATH} ${MODELPATH} --eval bbox --out ${OUTPATH}
echo '------------------------'
CUDA_VISIBLE_DEVICES=5 python ./tools/test_results_prw.py ${OUTPATH}
echo 'cbgm------------------------'
CUDA_VISIBLE_DEVICES=5 python ./tools/test_results_prw_cbgm.py ${OUTPATH}

