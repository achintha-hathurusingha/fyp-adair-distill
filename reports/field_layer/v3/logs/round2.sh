cd /home/minura/fyp-adair-distill/reports/field_layer/v3
source ~/miniforge3/etc/profile.d/conda.sh && conda activate adair-distill
until [ -f block_proxy_HSB-S.json ]; do sleep 15; done
NT=4 python -W ignore block_proxy.py HSB-LIN HSB-LIN-S > logs/proxy_c.log 2>&1 &
until [ -f block_proxy_HSB-SQ.json ]; do sleep 15; done
NT=4 python -W ignore block_proxy.py NAF --seed 1 > logs/proxy_d.log 2>&1
wait
