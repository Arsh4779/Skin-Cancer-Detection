import { useEffect, useRef, useState } from 'react';
import { Activity, ArrowRight, Check, CircleAlert, FileImage, Microscope, RotateCcw, ShieldCheck, Sparkles, Upload, X } from 'lucide-react';

const labels = {
  akiec: ['Actinic keratoses', 'A precancerous change of the skin'],
  bcc: ['Basal cell carcinoma', 'A common type of skin cancer'],
  bkl: ['Benign keratosis-like lesion', 'A group of benign skin growths'],
  df: ['Dermatofibroma', 'A common benign skin nodule'],
  mel: ['Melanoma', 'A potentially serious type of skin cancer'],
  nv: ['Melanocytic nevus', 'A common mole'],
  vasc: ['Vascular lesion', 'A benign blood-vessel-related lesion'],
};

function App() {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [modelReady, setModelReady] = useState(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    fetch('/api/health/').then((response) => response.json()).then((data) => setModelReady(data.model_ready)).catch(() => setModelReady(false));
  }, []);
  useEffect(() => {
    if (!file) { setPreview(''); return undefined; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function chooseImage(candidate) {
    setError('');
    setResult(null);
    if (!candidate) return;
    if (!candidate.type.startsWith('image/')) { setError('Please choose an image file, such as a JPEG or PNG.'); return; }
    if (candidate.size > 10 * 1024 * 1024) { setError('This image is over 10 MB. Choose a smaller file.'); return; }
    setFile(candidate);
  }

  async function analyze() {
    if (!file) return;
    setBusy(true); setError(''); setResult(null);
    const body = new FormData(); body.append('image', file);
    try {
      const response = await fetch('/api/predict/', { method: 'POST', body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'The image could not be analyzed.');
      setResult(data);
    } catch (err) { setError(err.message || 'Could not reach the prediction service. Is Django running?'); }
    finally { setBusy(false); }
  }

  function reset() { setFile(null); setResult(null); setError(''); if (inputRef.current) inputRef.current.value = ''; }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="DermaLens home"><span className="brand-mark"><Activity size={20} /></span><span>derma<span className="brand-light">lens</span></span></a>
        <div className="topbar-right"><span className={`service-dot ${modelReady === false ? 'offline' : ''}`} /><span>{modelReady === null ? 'Connecting to model' : modelReady ? 'Model ready' : 'Model unavailable'}</span><span className="topbar-divider"/><span className="research-tag"><Microscope size={14}/> Research demo</span></div>
      </header>

      <main id="top">
        <section className="hero">
          <div className="eyebrow"><span className="eyebrow-line"/> IMAGE CLASSIFICATION <span className="eyebrow-line"/></div>
          <h1>A closer look at<br/><em>skin health.</em></h1>
          <p className="hero-copy">Upload a dermatoscopic image to see how our research model classifies it across seven lesion categories.</p>
          <div className="hero-meta"><span><ShieldCheck size={16}/> Private by design</span><i/><span>HAM10000 research dataset</span></div>
        </section>

        <section className="workspace" aria-label="Image classifier">
          <div className="upload-card">
            <div className="card-heading"><div><div className="step-label">STEP 01 <span>·</span> YOUR IMAGE</div><h2>Upload an image</h2></div><span className="format-label">JPG · PNG · WEBP</span></div>
            {!file ? <button className={`dropzone ${dragging ? 'dragging' : ''}`} onClick={() => inputRef.current?.click()} onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(e) => { e.preventDefault(); setDragging(false); chooseImage(e.dataTransfer.files?.[0]); }}>
              <span className="upload-icon"><Upload size={21}/></span><strong>Drop your image here</strong><span className="drop-sub">or <b>browse files</b> from your device</span><span className="drop-limit">Maximum file size: 10 MB</span>
            </button> : <div className="image-preview"><img src={preview} alt="Selected lesion preview"/><div className="image-overlay"><span><FileImage size={15}/>{file.name}</span><button className="remove-image" aria-label="Remove image" onClick={reset}><X size={16}/></button></div></div>}
            <input ref={inputRef} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={(e) => chooseImage(e.target.files?.[0])}/>
            <div className="privacy-note"><ShieldCheck size={15}/><span>Your image is processed for this prediction and is not stored.</span></div>
            {error && <div className="error-banner"><CircleAlert size={17}/><span>{error}</span></div>}
            <button className="analyze-button" disabled={!file || busy || modelReady === false} onClick={analyze}>{busy ? <><span className="spinner"/> Analyzing image…</> : <>Analyze image <ArrowRight size={17}/></>}</button>
            {file && <button className="text-button" onClick={reset}><RotateCcw size={14}/> Choose a different image</button>}
          </div>

          <div className={`result-card ${result ? 'has-result' : ''}`}>
            {!result ? <div className="empty-result"><div className="result-art"><span className="orbit orbit-one"/><span className="orbit orbit-two"/><span className="art-center"><Sparkles size={23}/></span><span className="art-dot dot-one"/><span className="art-dot dot-two"/><span className="art-dot dot-three"/></div><div className="step-label">STEP 02 <span>·</span> MODEL OUTPUT</div><h2>Your results will<br/>appear here</h2><p>Upload an image and run the classifier to view its top predicted categories.</p><div className="result-foot"><span className="mini-pulse"/> Seven diagnostic classes <span className="foot-separator">·</span> Probability scores</div></div> : <div className="result-content">
              <div className="result-title-row"><div><div className="step-label">MODEL OUTPUT <span>·</span> COMPLETE</div><h2>Classification</h2></div><button className="icon-button" onClick={reset} aria-label="Clear result"><X size={18}/></button></div>
              <div className="prediction-box"><div className="prediction-icon"><Check size={19}/></div><div className="prediction-copy"><span>TOP MATCH</span><strong>{labels[result.prediction]?.[0] || result.prediction}</strong><small>{labels[result.prediction]?.[1]}</small></div><span className="confidence">{(result.confidence * 100).toFixed(1)}<small>%</small></span></div>
              {result.cancer_assessment && <div className={`cancer-assessment ${result.cancer_assessment.label.startsWith('Benign') ? 'benign' : ''}`} aria-live="polite"><div className="assessment-symbol"><ShieldCheck size={18}/></div><div className="assessment-copy"><span>BENIGN / CANCER-ASSOCIATED MODEL OUTPUT</span><strong>{result.cancer_assessment.label}</strong>{typeof result.cancer_assessment.cancer_associated_probability === 'number' ? <small>Cancer-associated classes: {(result.cancer_assessment.cancer_associated_probability * 100).toFixed(1)}% · Benign categories: {(result.cancer_assessment.benign_category_probability * 100).toFixed(1)}%</small> : <small>{result.cancer_assessment.warning}</small>}</div></div>}
              <div className="probability-heading"><span>OTHER LIKELY CATEGORIES</span><span>MODEL SCORE</span></div>
              <div className="probability-list">{result.probabilities.map((item, index) => <div className={`probability-row ${index === 0 ? 'leading' : ''}`} key={item.label}><div className="probability-label"><span className="rank">0{index + 1}</span><span>{labels[item.label]?.[0] || item.label}</span></div><div className="bar-track"><span style={{ width: `${Math.max(2, item.score * 100)}%` }}/></div><span className="score-value">{(item.score * 100).toFixed(1)}%</span></div>)}</div>
              <button className="new-analysis" onClick={reset}><RotateCcw size={15}/> Analyze another image</button>
            </div>}
          </div>
        </section>

        <section className="notice"><div className="notice-icon"><CircleAlert size={18}/></div><div><strong>For research and education only</strong><p>This tool is not a medical device and does not provide a diagnosis. A benign-category result cannot rule out cancer. Predictions may be inaccurate; consult a qualified healthcare professional about any skin concern.</p></div></section>
        <section className="how-it-works"><div className="eyebrow"><span className="eyebrow-line"/> ABOUT THE MODEL <span className="eyebrow-line"/></div><div className="about-grid"><article><span className="about-number">01</span><h3>Image in</h3><p>A dermatoscopic image is resized and prepared for the classifier.</p></article><article><span className="about-number">02</span><h3>Seven categories</h3><p>The model compares patterns against seven HAM10000 diagnosis labels.</p></article><article><span className="about-number">03</span><h3>Scores out</h3><p>Scores show the model’s relative predictions, not a medical risk estimate.</p></article></div></section>
      </main>
      <footer><a className="brand footer-brand" href="#top"><span className="brand-mark"><Activity size={17}/></span><span>derma<span className="brand-light">lens</span></span></a><span>Built for machine learning research <i/> Not for clinical use</span><span>HAM10000 · 7 classes</span></footer>
    </div>
  );
}

export default App;
