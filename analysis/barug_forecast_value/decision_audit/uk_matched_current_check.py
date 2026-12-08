"""Fixed 12 UTC GFS vintages and matched history-to-weather current interventions.

Fit upstream current and RC strictly in 2021. Both HGB readouts train on matured
daily forecasts from 2022 onwards and use identical history/augmented currents.
Primary comparison is the endpoint; window maximum is a separate secondary test.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from uk_multiyear_eval import HOURLY_DIR, RESULTS, build_gfs_hourly_for_site, load_combined_gfs, model
from uk_tail_conformal_upgrade import prepare_asset_frame


COMMON = ["asset_idx","T0","dT_1h","dT_6h","T_past_peak24","I0","I0_sq","I_roll6","A0","W0",
          "air_mean","air_max","air_min","air_end","wind_mean","wind_max","wind_min","wind_end",
          "wind_gt15_cnt","wind_gt20_cnt","doy_sin","doy_cos"]


def score(farm, window, data):
    data = data.sort_values(["origin","asset"]).reset_index(drop=True)
    month = data.origin.dt.to_period("M")
    test_dates = data.origin >= "2022-07-01"
    designs = {"no_service": (COMMON,"T0")}
    for tag, prefix in [("history","ih"),("weather","iw")]:
        current = [prefix+"_"+stat for stat in ["mean","max","end","sq_mean"]]
        designs["direct_"+tag] = (COMMON+current, "T0")
        rc = "rc_"+tag
        designs["hybrid_"+tag] = (COMMON+current+[rc], rc)
    pred = pd.DataFrame(np.nan,index=data.index,columns=list(designs))
    for period in month[test_dates].unique():
        train, test = data.end_time < period.start_time, month == period
        assert data.loc[train,"end_time"].max() < data.loc[test,"origin"].min()
        for key,(cols,base) in designs.items():
            fit=HistGradientBoostingRegressor(loss="absolute_error", max_iter=120, max_leaf_nodes=20,
                learning_rate=.06,min_samples_leaf=20,l2_regularization=1.,categorical_features=[0],
                early_stopping=False,random_state=2026)
            fit.fit(data.loc[train,cols], (data.actual-data[base])[train])
            pred.loc[test,key]=data.loc[test,base]+fit.predict(data.loc[test,cols])
    result=data.loc[test_dates,["origin","asset","actual"]].join(pred).assign(farm=farm, target=window)
    assert result.notna().all().all()
    return result


def run():
    forecasts=[]
    gfs=load_combined_gfs()
    for site,end,num in [("kelmarsh",2024,6),("penmanshiel",2024,14),("towie",2025,21)]:
        wx=build_gfs_hourly_for_site(site, "wind_10m_ms", gfs)
        hourly=pd.read_csv(HOURLY_DIR/f"{site}_2021_{end}.csv.gz",parse_dates=["time"])
        for window in ["endpoint","window_max"]:
            frames=[]
            for i,(_,asset) in enumerate(hourly.groupby("asset")):
                frames.append(prepare_asset_frame(asset,wx,i,"2022-01-01","2022-07-01",f"{end+1}-01-01",
                    window=="window_max",noon_training=True,physical_fit_end="2022-01-01"))
            frame=pd.concat(frames,ignore_index=True)
            assert frame.asset.nunique()==num
            forecasts.append(score(site,window,frame))
            print(site,window,len(forecasts[-1]),flush=True)
    all_data=pd.concat(forecasts,ignore_index=True)
    all_data.to_csv(RESULTS/"uk_matched_current_daily.csv.gz",index=False)
    return summarize(all_data)


def summarize(all_data: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute monthly-weighted mechanism contrasts and 7-day block CIs from daily forecasts."""
    if all_data is None:
        all_data=pd.read_csv(RESULTS/"uk_matched_current_daily.csv.gz",parse_dates=["origin"])
    rows=[]
    for (farm,target),d in all_data.groupby(["farm","target"]):
        errors=d[["no_service","direct_history","direct_weather","hybrid_history","hybrid_weather"]].sub(d.actual,axis=0).abs()
        gains=pd.DataFrame(dict(origin=d.origin, direct_gain=errors.direct_history-errors.direct_weather,
            hybrid_gain=errors.hybrid_history-errors.hybrid_weather, system_gain=errors.no_service-errors.hybrid_weather,
            same_current_gain=errors.direct_weather-errors.hybrid_weather))
        gains["interaction"]=gains.hybrid_gain-gains.direct_gain
        by_day=gains.groupby("origin",as_index=False).mean()
        by_day["month"]=by_day.origin.dt.strftime("%Y-%m")
        for metric in gains.columns.drop("origin"):
            lo,hi=model.block_interval(by_day,metric,7)
            rows.append(dict(farm=farm,target=target,metric=metric,days=len(by_day),pairs=len(d),
                             mean=by_day.groupby("month")[metric].mean().mean(),lo=lo,hi=hi))
    summary=pd.DataFrame(rows)
    summary.to_csv(RESULTS/"uk_matched_current_summary.csv",index=False)
    print(summary[summary.metric.isin(["interaction","system_gain"])].to_string(index=False))
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--compare",action="store_true")
    with threadpool_limits(limits=1):
        if parser.parse_args().compare:
            summarize()
        else:
            run()
