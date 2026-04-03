import React, { useState } from "react";
import "./App.css";

const BASE_URL = "http://127.0.0.1:5000";

function App() {
  const [imagePreview, setImagePreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setImagePreview(URL.createObjectURL(file));
    setLoading(true);
    setResult(null);

    const formData = new FormData();
    formData.append("image", file);

    try {
      const res = await fetch(`${BASE_URL}/api/compare`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error(err);
    }

    setLoading(false);
  };

  const isStroke = result?.predict?.class === "Stroke";

  return (
    <div className="page">

      {/* HEADER */}
      <div className="header">
        <h1 className="logo">
          Deep Learning for Brain Stroke Detection <br />
          Under Adversarial Threats
        </h1>
      </div>

      {/* MAIN */}
      <div className="container">

        {/* LEFT CARD */}
        <div className="card">
          <h2 className="cardTitle">Upload MRI Scan</h2>

          <label className="uploadBox">
            <input type="file" onChange={handleUpload} hidden />
            <p>Upload Brain MRI Scan</p>
            <p>Click to browse (JPG, PNG)</p>
          </label>

          {imagePreview && (
            <img src={imagePreview} alt="preview" className="preview" />
          )}

          {loading && <p className="loading">Processing...</p>}
        </div>

        {/* RIGHT CARD */}
        <div className="card">
          {!result && (
          <div className="placeholder">
            <p>No prediction yet</p>
            <span>Upload an MRI scan to compare models</span>
          </div>
        )}

        {result && (
          <>
            <h3 className="compareTitle">Model Comparison</h3>

            {Object.entries(result.results).map(([model, data]) => (
              <div
                key={model}
                className={`resultRow ${
                  result.best_model === model ? "bestModel" : ""
                }`}
              >
                <p><b>{model}</b></p>
                <p>Prediction: {data.class}</p>
                <p>Confidence: {data.confidence.toFixed(5)}</p>
              </div>
            ))}

            <hr />

            <h3 className="best">
              Best Model: {result.best_model}
            </h3>
          </>
        )}
        </div>

      </div>
    </div>
  );
}

export default App;