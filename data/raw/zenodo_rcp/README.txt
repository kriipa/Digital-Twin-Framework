Data and results for: Reservoir Conformal Prediction for Greenhouse Climate Forecasting under Seasonal and Control-Induced Distribution Shifts
Code: https://github.com/lsngmin/rescp-greenhouse (Zenodo concept DOI 10.5281/zenodo.23754280)

Unzip each archive in the root of the code repository; the paths below are relative to that root.

data.zip         data/kangwon.parquet, data/agc1_ref.parquet   10-min tables (nine inputs, four targets, valid flag, split)
                 data/splits.json                               train / calib / test dates
results.zip      results/<dataset>/<model>/seed<k>/            pred.csv (point forecasts), model files, metrics.json,
                                                               rescp_{T,RH}_a90_w2000_T0.3.csv (ResCP intervals), rescp_metrics.json,
                                                               base_{swcp,aci}_{T,RH}.csv (baseline intervals), base_metrics.json
                 results/<dataset>/<model>/                    tuning.json, rescp_summary_a90_w2000_T0.3.json, base_summary.json
results_sim.zip  results_sim/baseline_2011.csv                 open-loop run of the rule-based controller, Amsterdam 2011
                 data_sim/sim_2011.parquet, splits_sim_2011.json   simulation dataset in the same format as the measured data
                 results_sim/pred/sim_2011/<model>/            forecasters trained on the simulation dataset
                 results_sim/closed_2011/<mode>/<model>/seed<k>/{trace.csv,metrics.json}
                     mode: baseline, D2 (interval-based control), P / P2 / P3 (point-forecast control, delta = 0 / 1.0 / 1.5 degC)
                 results_sim/closed_2011/{all_runs,summary}.csv
figs.zip         figs/                                          figures of the paper (PDF and PNG)

Datasets: kangwon = Korea (Mendeley Data doi:10.17632/mwg293k2r9.2, CC BY 4.0, with KMA ASOS 211 outdoor data, KOGL type 1);
          agc1_ref = Netherlands (Autonomous Greenhouse Challenge 2018, Reference compartment, 4TU doi:10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a, CC0).
Models: lgbm, gru, xlstm, moderntcn, timemixer, patchtst, itransformer; seeds 0-4.
