"""Prices new loads that only have city names: adds coordinates and market data."""
import numpy as np
import pandas as pd

from model import RateModel
from predict import load_all

COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


class Pricer:
    def __init__(self):
        self.train, self.validation = load_all()
        self.loads = pd.concat([self.train, self.validation], ignore_index=True)
        self.model = RateModel().fit(self.train)
        self.market = self.loads.groupby("date")[["market_index", "market_shock"]].mean()
        cities = self.loads.drop_duplicates("pickup").set_index("pickup")[["pickup_lat", "pickup_lon"]]
        self.cities = cities.set_axis(["lat", "lon"], axis=1).rename_axis("city").sort_index()

    def problems(self, loads: pd.DataFrame) -> pd.Series:
        """Why each load cannot be priced. Empty when it can."""
        distance = pd.to_numeric(loads["distance"], errors="coerce")
        weight = pd.to_numeric(loads["weight"], errors="coerce")
        checks = {
            "unknown pickup city": ~loads["pickup"].isin(self.cities.index),
            "unknown delivery city": ~loads["delivery"].isin(self.cities.index),
            "distance must be above 0": ~(distance > 0),
            "weight is not a number": weight.isna() & loads["weight"].notna(),
            "equipment must be " + ", ".join(EQUIPMENT): ~loads["equipment"].isin(EQUIPMENT),
            "date must be in 2025": ~pd.to_datetime(loads["date"], errors="coerce").isin(self.market.index),
        }
        text = pd.Series("", index=loads.index)
        for reason, failed in checks.items():
            text = text.where(~failed, text + reason + "; ")
        return text.str.removesuffix("; ")

    def price(self, loads: pd.DataFrame, use_lane: bool = True) -> np.ndarray:
        """Rate in dollars of loads that have no problem."""
        data = loads[COLUMNS].copy()
        data["date"] = pd.to_datetime(data["date"])
        data[["distance", "weight"]] = data[["distance", "weight"]].apply(pd.to_numeric).astype(float)
        for side in ("pickup", "delivery"):
            data[[f"{side}_lat", f"{side}_lon"]] = self.cities.loc[data[side]].to_numpy()
        data = data.join(self.market, on="date")
        if not use_lane:
            data["pickup"] = ""  # an unknown city name turns the lane adjustment off
        return self.model.predict(data)

    def steps(self, load: dict) -> pd.Series:
        """Price after each detail of the load is added, starting from a plain trip."""
        plain = {**load, "equipment": "Dry Van", "weight": self.model.weight_median_, "date": self.market.index[0]}
        with_equipment = {**plain, "equipment": load["equipment"]}
        with_weight = {**with_equipment, "weight": load["weight"]}
        prices = self.price(pd.DataFrame([plain, with_equipment, with_weight, load]), use_lane=False)
        return pd.Series([*prices, self.price(pd.DataFrame([load]))[0]], index=[
            "Distance and location", f"Equipment: {load['equipment']}", f"Weight: {load['weight']:,} lb",
            f"Date: {load['date']:%d %B}", "This lane's own level"])

    def by_day(self, load: dict, start: str, end: str) -> pd.Series:
        """Price of the same load on every day of a period."""
        days = pd.date_range(start, end)
        return pd.Series(self.price(pd.DataFrame([load] * len(days)).assign(date=days)), index=days)

    def usual_distance(self, pickup: str, delivery: str) -> int:
        """Median distance of past loads on the lane, or an estimate from coordinates."""
        lane = self.loads[(self.loads["pickup"] == pickup) & (self.loads["delivery"] == delivery)]
        if len(lane):
            return round(lane["distance"].median())
        (lat1, lon1), (lat2, lon2) = np.radians(self.cities.loc[[pickup, delivery]].to_numpy())
        arc = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        return max(70, round(1.18 * 2 * 3959 * np.arcsin(np.sqrt(arc))))  # roads are 18% longer
