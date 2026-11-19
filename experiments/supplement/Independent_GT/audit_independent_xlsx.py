from pathlib import Path
import json
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(r"D:\Development\paper\data\main\Independent_GasTurbine_5.68MW_2017H2")
FILES = [
    "Raw 6months reading of Gas turbine..xlsx",
    "Revised_Data_Turbine.xlsx",
    "Revised_Correlation_Matrices.xlsx",
]


def main():
    report = {}
    for filename in FILES:
        path = ROOT / filename
        wb = load_workbook(path, read_only=True, data_only=False)
        info = {"sheets": []}
        for ws in wb.worksheets:
            rows = list(ws.iter_rows(min_row=1, max_row=min(ws.max_row, 6), values_only=True))
            formulas = 0
            for row in ws.iter_rows():
                for cell in row:
                    if cell.data_type == "f":
                        formulas += 1
            info["sheets"].append({
                "title": ws.title,
                "max_row": ws.max_row,
                "max_column": ws.max_column,
                "merged_ranges": len(getattr(ws, "merged_cell_ranges", [])),
                "formula_cells": formulas,
                "preview": rows,
            })
        report[filename] = info
        wb.close()

    for filename in FILES[:2]:
        df = pd.read_excel(ROOT / filename)
        info = {
            "shape": list(df.shape),
            "columns": df.columns.tolist(),
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        }
        for col in df.columns:
            if "time" in str(col).lower() or "date" in str(col).lower():
                values = pd.to_datetime(df[col], errors="coerce")
                info["time_column"] = col
                info["time_start"] = str(values.min())
                info["time_end"] = str(values.max())
                info["time_monotonic"] = bool(values.is_monotonic_increasing)
                info["time_duplicates"] = int(values.duplicated().sum())
                diffs = values.sort_values().diff().value_counts().head(10)
                info["common_intervals"] = {str(k): int(v) for k, v in diffs.items()}
        report[filename]["dataframe"] = info
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
