#!/usr/bin/env python3
"""Candle prediction web app."""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from engine import PAIRS, check_closed_candle, mark_right, mark_wrong, predict, recent, stats

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html", pairs=PAIRS)


@app.post("/api/predict")
def api_predict():
    data = request.get_json(force=True)
    try:
        result = predict(str(data.get("symbol", "")).upper(), str(data.get("timeframe", "")).upper())
        result["stats"] = stats()
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/feedback")
def api_feedback():
    data = request.get_json(force=True)
    pred_id = int(data.get("id"))
    action = str(data.get("action", "")).lower()
    try:
        if action == "wrong":
            result = mark_wrong(pred_id)
        elif action == "right":
            result = mark_right(pred_id)
        elif action == "check":
            result = check_closed_candle(pred_id)
        else:
            return jsonify({"error": "Unknown action"}), 400
        result["stats"] = stats()
        result["recent"] = recent()
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/history")
def api_history():
    return jsonify({"recent": recent(), "stats": stats()})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8765, debug=False)
