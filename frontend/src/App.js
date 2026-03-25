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
      const res1 = await fetch(`${BASE_URL}/api/predict`, {
        method: "POST",
        body: formData,
      });
      const predictData = await res1.json();

      const formData2 = new FormData();
      formData2.append("image", file);

      const res2 = await fetch(`${BASE_URL}/api/adversarial`, {
        method: "POST",
        body: formData2,
      });
      const advData = await res2.json();

      setResult({
        predict: predictData,
        adv: advData,
      });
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
            <p>📤 Upload Brain MRI Scan</p>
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
              <span>Upload an MRI scan to begin</span>
            </div>
          )}

          {result && (
            <>
              <h3 className={isStroke ? "stroke" : "normal"}>
                {isStroke ? "⚠ Stroke Detected" : "✅ Normal"}
              </h3>

              <p><b>Confidence:</b> {result.predict.confidence.toFixed(5)}</p>

              <hr />

              <h4>Adversarial Analysis</h4>

              <p>
                Original: {result.adv.original.class} (
                {result.adv.original.confidence.toFixed(5)})
              </p>

              <p>
                Adversarial: {result.adv.adversarial.class} (
                {result.adv.adversarial.confidence.toFixed(5)})
              </p>

              <p>
                Detected:{" "}
                {result.adv.detection.is_adversarial ? "⚠ YES" : "NO"}
              </p>

              <p>
                Confidence Drop:{" "}
                {result.adv.detection.confidence_drop.toFixed(5)}
              </p>
            </>
          )}
        </div>

      </div>
    </div>
  );
}

export default App;