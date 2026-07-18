
#!/bin/bash

CONFIGPATH='./configs/mfps/mfps_r50_uestc.py'
MODELPATH='work_dirs/uestc/latest.pth'
OUTPATH='work_dirs/uestc_results.pkl'

CUDA_VISIBLE_DEVICES=4 python ./tools/test.py ${CONFIGPATH} ${MODELPATH}  --eval bbox --out ${OUTPATH}
echo '------------------------'
CUDA_VISIBLE_DEVICES=4 python ./tools/test_results_uestc.py ${OUTPATH}
echo 'cbgm------------------------'
CUDA_VISIBLE_DEVICES=4 python ./tools/test_results_uestc_cbgm.py ${OUTPATH}

