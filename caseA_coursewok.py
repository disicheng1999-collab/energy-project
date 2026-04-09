import pandas as pd
import numpy as np
from scipy.optimize import linprog
import matplotlib.pyplot as plt
from pathlib import Path

DATA_FILE = "caseA_smart_home_30min_summer.csv"
DT = 0.5
CAPACITY_KWH = 5.0
P_CH_MAX_KW = 2.5
P_DIS_MAX_KW = 2.5
ETA_CH = 0.95
ETA_DIS = 0.95
SOC_INIT = 2.5

def load_data(path=DATA_FILE):
    return pd.read_csv(path, parse_dates=["timestamp"])

def baseline(df):
    out = df.copy()
    out["load_kw"] = out["base_load_kw"]
    out["pv_to_load_kw"] = np.minimum(out["pv_kw"], out["base_load_kw"])
    out["grid_import_kw"] = np.maximum(out["base_load_kw"] - out["pv_kw"], 0)
    out["grid_export_kw"] = np.maximum(out["pv_kw"] - out["base_load_kw"], 0)
    out["battery_charge_kw"] = 0.0
    out["battery_discharge_kw"] = 0.0
    out["soc_kwh"] = SOC_INIT
    out["step_cost_gbp"] = (
        out["grid_import_kw"] * DT * out["import_tariff_gbp_per_kwh"]
        - out["grid_export_kw"] * DT * out["export_price_gbp_per_kwh"]
    )
    out["import_tariff"] = out["import_tariff_gbp_per_kwh"]
    out["export_price"] = out["export_price_gbp_per_kwh"]
    return out

def self_consumption(df):
    soc = SOC_INIT
    rows = []
    for _, row in df.iterrows():
        pv = row["pv_kw"]
        load = row["base_load_kw"]
        imp = row["import_tariff_gbp_per_kwh"]
        exp = row["export_price_gbp_per_kwh"]

        pv_to_load = min(pv, load)
        pv_surplus = max(pv - load, 0)
        load_remaining = max(load - pv, 0)

        batt_dis = batt_ch = grid_import = grid_export = 0.0

        if load_remaining > 0:
            max_dis_by_soc = soc * ETA_DIS / DT
            batt_dis = min(load_remaining, P_DIS_MAX_KW, max_dis_by_soc)
            soc -= (batt_dis * DT) / ETA_DIS
            load_remaining -= batt_dis

        grid_import = load_remaining

        if pv_surplus > 0:
            max_ch_by_soc = (CAPACITY_KWH - soc) / (ETA_CH * DT)
            batt_ch = min(pv_surplus, P_CH_MAX_KW, max_ch_by_soc)
            soc += batt_ch * DT * ETA_CH
            pv_surplus -= batt_ch

        grid_export = pv_surplus
        soc = min(max(soc, 0), CAPACITY_KWH)

        rows.append({
            "timestamp": row["timestamp"],
            "pv_kw": pv,
            "load_kw": load,
            "import_tariff": imp,
            "export_price": exp,
            "pv_to_load_kw": pv_to_load,
            "battery_charge_kw": batt_ch,
            "battery_discharge_kw": batt_dis,
            "grid_import_kw": grid_import,
            "grid_export_kw": grid_export,
            "soc_kwh": soc,
            "step_cost_gbp": grid_import * DT * imp - grid_export * DT * exp,
        })
    return pd.DataFrame(rows)

def optimise_lp(df, degradation_cost_per_kwh=0.0):
    n = len(df)
    pv = df["pv_kw"].to_numpy()
    load = df["base_load_kw"].to_numpy()
    imp = df["import_tariff_gbp_per_kwh"].to_numpy()
    exp = df["export_price_gbp_per_kwh"].to_numpy()

    # variable order per timestep: [import, export, charge, discharge, soc]
    m = 5 * n
    c = np.zeros(m)
    for t in range(n):
        c[t] = imp[t] * DT
        c[n + t] = -exp[t] * DT
        c[2 * n + t] = degradation_cost_per_kwh * DT
        c[3 * n + t] = degradation_cost_per_kwh * DT

    Aeq, beq = [], []

    # energy balance
    for t in range(n):
        row = np.zeros(m)
        row[t] = 1
        row[n + t] = -1
        row[2 * n + t] = -1
        row[3 * n + t] = 1
        Aeq.append(row)
        beq.append(load[t] - pv[t])

    # SOC dynamics
    for t in range(n):
        row = np.zeros(m)
        row[4 * n + t] = 1
        row[2 * n + t] = -ETA_CH * DT
        row[3 * n + t] = DT / ETA_DIS
        if t > 0:
            row[4 * n + t - 1] = -1
            rhs = 0
        else:
            rhs = SOC_INIT
        Aeq.append(row)
        beq.append(rhs)

    # terminal SOC >= initial SOC
    Aub = np.zeros((1, m))
    Aub[0, 5 * n - 1] = -1
    bub = np.array([-SOC_INIT])

    bounds = (
        [(0, None)] * n
        + [(0, None)] * n
        + [(0, P_CH_MAX_KW)] * n
        + [(0, P_DIS_MAX_KW)] * n
        + [(0, CAPACITY_KWH)] * n
    )

    result = linprog(
        c,
        A_ub=Aub,
        b_ub=bub,
        A_eq=np.array(Aeq),
        b_eq=np.array(beq),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)

    x = result.x
    out = pd.DataFrame({
        "timestamp": df["timestamp"],
        "grid_import_kw": x[:n],
        "grid_export_kw": x[n:2*n],
        "battery_charge_kw": x[2*n:3*n],
        "battery_discharge_kw": x[3*n:4*n],
        "soc_kwh": x[4*n:5*n],
        "pv_kw": pv,
        "load_kw": load,
        "import_tariff": imp,
        "export_price": exp,
    })
    out["pv_to_load_kw"] = np.minimum(out["pv_kw"], out["load_kw"])
    out["step_cost_gbp"] = (
        out["grid_import_kw"] * DT * out["import_tariff"]
        - out["grid_export_kw"] * DT * out["export_price"]
        + degradation_cost_per_kwh * DT * (out["battery_charge_kw"] + out["battery_discharge_kw"])
    )
    return out

def summarise(out):
    return {
        "total_cost_gbp": out["step_cost_gbp"].sum(),
        "grid_import_kwh": out["grid_import_kw"].sum() * DT,
        "grid_export_kwh": out["grid_export_kw"].sum() * DT,
        "pv_to_load_kwh": out["pv_to_load_kw"].sum() * DT,
        "battery_charge_kwh": out["battery_charge_kw"].sum() * DT,
        "battery_discharge_kwh": out["battery_discharge_kw"].sum() * DT,
        "battery_throughput_kwh": ((out["battery_charge_kw"] + out["battery_discharge_kw"]) * DT).sum(),
        "final_soc_kwh": out["soc_kwh"].iloc[-1],
    }

def verify(out):
    residual = (
        out["grid_import_kw"]
        + out["pv_kw"]
        + out["battery_discharge_kw"]
        - out["load_kw"]
        - out["battery_charge_kw"]
        - out["grid_export_kw"]
    )
    return {
        "max_energy_balance_residual_kw": float(np.abs(residual).max()),
        "soc_min_kwh": float(out["soc_kwh"].min()),
        "soc_max_kwh": float(out["soc_kwh"].max()),
        "terminal_soc_kwh": float(out["soc_kwh"].iloc[-1]),
    }

def main():
    df = load_data(DATA_FILE)

    baseline_out = baseline(df)
    self_out = self_consumption(df)
    opt_out = optimise_lp(df, degradation_cost_per_kwh=0.0)
    deg_out = optimise_lp(df, degradation_cost_per_kwh=0.02)

    print("Baseline:", summarise(baseline_out))
    print("Self-consumption:", summarise(self_out))
    print("Optimised:", summarise(opt_out))
    print("Optimised + degradation:", summarise(deg_out))
    print("Verification:", verify(opt_out))

    baseline_out.to_csv("caseA_baseline_results.csv", index=False)
    self_out.to_csv("caseA_self_consumption_results.csv", index=False)
    opt_out.to_csv("caseA_optimised_results.csv", index=False)
    deg_out.to_csv("caseA_degradation_extension_results.csv", index=False)

if __name__ == "__main__":
    main()
