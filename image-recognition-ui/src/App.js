import React, { useState } from "react";
import axios from "axios";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    setFile(selectedFile);
    setResult(null);

    if (selectedFile) {
      setPreview(URL.createObjectURL(selectedFile));
    }
  };

  const handleUpload = async () => {
    if (!file) return alert("Please select an image first!");

    const formData = new FormData();
    formData.append("file", file);

    setLoading(true);
    try {
      const res = await axios.post("http://127.0.0.1:5000/predict", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setResult(res.data);
    } catch (err) {
      console.error(err);
      alert("Error uploading image");
    }
    setLoading(false);
  };

  return (
    <div style={styles.container}>
      <h1 style={styles.title}>Image Recognition App</h1>

      <div style={styles.card}>
        <input type="file" onChange={handleFileChange} style={styles.fileInput} />
        {preview && (
          <div style={styles.previewContainer}>
            <img src={preview} alt="preview" style={styles.previewImage} />
          </div>
        )}
        <button onClick={handleUpload} disabled={loading} style={styles.button}>
          {loading ? "Predicting..." : "Upload & Predict"}
        </button>
      </div>

      {result && (
        <div style={styles.resultCard}>
          <h2>Prediction: {result.label}</h2>
          <h3>Top Probabilities:</h3>
          <ul style={styles.list}>
            {result.probabilities
              .map((p, i) => ({ label: i, prob: p }))
              .sort((a, b) => b.prob - a.prob)
              .slice(0, 3)
              .map((item, idx) => (
                <li key={idx}>
                  Class {item.label} → {(item.prob * 100).toFixed(2)}%
                </li>
              ))}
          </ul>
        </div>
      )}
    </div>
  );
}

const styles = {
  container: {
    textAlign: "center",
    padding: "30px",
    fontFamily: "Arial, sans-serif",
    backgroundColor: "#f8f9fa",
    minHeight: "100vh",
  },
  title: {
    marginBottom: "20px",
  },
  card: {
    background: "#fff",
    padding: "20px",
    borderRadius: "12px",
    boxShadow: "0 4px 8px rgba(0,0,0,0.1)",
    display: "inline-block",
  },
  fileInput: {
    marginBottom: "15px",
  },
  previewContainer: {
    margin: "10px 0",
  },
  previewImage: {
    maxWidth: "200px",
    borderRadius: "8px",
  },
  button: {
    padding: "10px 20px",
    border: "none",
    background: "#007bff",
    color: "#fff",
    borderRadius: "8px",
    cursor: "pointer",
    fontSize: "16px",
  },
  resultCard: {
    marginTop: "30px",
    background: "#fff",
    padding: "20px",
    borderRadius: "12px",
    display: "inline-block",
    boxShadow: "0 4px 8px rgba(0,0,0,0.1)",
  },
  list: {
    listStyleType: "none",
    padding: 0,
    textAlign: "center",
  },
};

export default App;
