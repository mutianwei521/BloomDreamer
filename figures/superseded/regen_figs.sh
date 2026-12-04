cd /root/dual_rssm_data
python3 /mnt/d/usv_staging/make_fig5.py 2>/dev/null
python3 /mnt/d/usv_staging/render_fig3.py 2>/dev/null
python3 /mnt/d/usv_staging/render_fig6.py 2>/dev/null
python3 /mnt/d/usv_staging/render_champion_fig.py 2>/dev/null
F="/mnt/d/USV具身20261013/docs/figures"
cp /root/wm_prediction_accuracy.png "$F/fig2_world_model.png"
cp /root/fig5_continuation.png "$F/fig5_continuation.png"
cp /root/fig3_new.png "$F/fig3_baselines.png"
cp /root/fig6_new.png "$F/fig6_domain_adapt.png"
cp /root/champion_fig.png "$F/fig7_champion_verification.png"
mv "$F/fig7_patrol.png" "$F/fig8_patrol.png" 2>/dev/null
rm -f "$F/fig5_domain.png" "$F/fig6_verification.png"
ls "$F"
