import { useState, useMemo } from "react";
import axios from "axios";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";

export default function Home() {
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const isValidYouTube = useMemo(() => {
    if (!youtubeUrl) return false;
    try {
      const u = new URL(youtubeUrl);
      const host = u.hostname.replace(/^www\./, "");
      const isYtHost =
        host === "youtube.com" || host === "youtu.be" || host.endsWith(".youtube.com");
      const hasClassicId = u.searchParams.get("v");
      const hasShortsId = u.pathname.startsWith("/shorts/") && u.pathname.split("/").pop().length > 5;
      const hasShortLinkId = host === "youtu.be" && u.pathname.length > 1;
      return isYtHost && (hasClassicId || hasShortsId || hasShortLinkId);
    } catch {
      return false;
    }
  }, [youtubeUrl]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await axios.post(`${API_BASE}/process_video`, {
        youtube_url: youtubeUrl.trim(),
      });
      setResult(res.data);
    } catch (err) {
      console.error("API error:", err.response?.data || err.message);
      setError(err.response?.data?.detail || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  const handlePasteSample = () => {
    setYoutubeUrl("https://www.youtube.com/watch?v=dQw4w9WgXcQ");
  };

  const downloadBase64 = (base64, fileName, mime = "image/png") => {
    try {
      const linkSource = `data:${mime};base64,${base64}`;
      const a = document.createElement("a");
      a.href = linkSource;
      a.download = fileName;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } catch {}
  };

  return (
    <div className="ai-app">
      <div className="bg-orb orb-1" />
      <div className="bg-orb orb-2" />
      <header className="hero">
        <div className="brand">
          <span className="logo" aria-hidden>
            <svg viewBox="0 0 24 24" width="24" height="24" role="img" aria-label="Logo">
              <path d="M12 2l1.9 5.6h5.9l-4.8 3.5 1.9 5.9L12 14.8 7.1 17l1.9-5.9L4.2 7.6h5.9L12 2z" />
            </svg>
          </span>
          <h1>AI Product Imagery</h1>
        </div>
        <p className="subtitle">
          Extract the best frame, segment the product, and generate enhanced shots — all from a YouTube link.
        </p>
      </header>

      <main className="card">
        <form className="form" onSubmit={handleSubmit} noValidate>
          <label htmlFor="youtubeUrl" className="label">YouTube URL</label>

          <div className={`input-row ${youtubeUrl && !isValidYouTube ? "invalid" : ""}`}>
            <span className="input-icon" aria-hidden>
              <svg viewBox="0 0 24 24" width="18" height="18">
                <path d="M10 15l5.2-3L10 9v6z" />
                <path d="M21.8 8.2s-.2-1.6-.8-2.3c-.8-.8-1.7-.8-2.1-.9C16.6 4.8 12 4.8 12 4.8h0s-4.6 0-6.9.2c-.4 0-1.3.1-2.1.9-.6.7-.8 2.3-.8 2.3S2 9.9 2 11.6v.7c0 1.7.2 3.4.2 3.4s.2 1.6.8 2.3c.8.8 1.9.8 2.3.9C7.4 19 12 19 12 19s4.6 0 6.9-.2c.4 0 1.3-.1 2.1-.9.6-.7.8-2.3.8-2.3s.2-1.7.2-3.4v-.7c0-1.7-.2-3.4-.2-3.4z" />
              </svg>
            </span>
            <input
              id="youtubeUrl"
              type="url"
              inputMode="url"
              placeholder="e.g. https://www.youtube.com/watch?v=VIDEO_ID"
              value={youtubeUrl}
              onChange={(e) => setYoutubeUrl(e.target.value)}
              aria-invalid={!!youtubeUrl && !isValidYouTube}
              aria-describedby="urlHelp"
              required
              disabled={loading}
            />
            <button type="button" className="ghost" onClick={handlePasteSample} title="Paste a sample" disabled={loading}>
              Sample
            </button>
            <button className="primary" type="submit" disabled={!isValidYouTube || loading}>
              {loading ? <span className="spinner" aria-label="Processing" /> : "Process Video"}
            </button>
          </div>

          <small id="urlHelp" className="help">
            Paste a full YouTube URL (supports youtu.be and youtube.com/watch?v=…).
          </small>
        </form>

        {error && (
          <div className="alert" role="alert">
            <div className="alert-icon" aria-hidden>⚠️</div>
            <div className="alert-content">
              <strong>Request failed:</strong> {error}
            </div>
            <button className="alert-close" aria-label="Dismiss error" onClick={() => setError("")}>✕</button>
          </div>
        )}

        {loading && (
          <div className="loading-block" aria-live="polite">
            <div className="skeleton banner" />
            <div className="progress"><div className="bar" /></div>
            <p className="loading-copy">Analyzing frames, segmenting product, enhancing shots…</p>
          </div>
        )}

        {/* Results */}
        {result && !loading && (
          <section className="results">
            {/* Multi-product (preferred path) */}
            {Array.isArray(result.products) && result.products.length > 0 ? (
              <>
                <div className="section-head">
                  <h2>Detected Products</h2>
                  <span className="muted">
                    {result.products.length} product{result.products.length > 1 ? "s" : ""} •&nbsp;
                    Frames: {result.frames_extracted} • Candidates: {result.candidates_considered}
                  </span>
                </div>

                <div className="grid">
                  {result.products.map((p) => (
                    <article className="grid-item" key={p.product_id}>
                      <header style={{ padding: "10px" }}>
                        <strong>{p.name || "Product"}</strong>
                        <div className="muted" style={{ fontSize: 12 }}>
                          Best frame index: {p.best_index_original}
                        </div>
                      </header>

                      {/* Best frame */}
                      <figure className="hero-image">
                        <img
                          loading="lazy"
                          src={
                            p.urls?.best_frame
                              ? `${API_BASE}${p.urls.best_frame}`
                              : `data:image/jpeg;base64,${p.best_frame_b64}`
                          }
                          alt={`${p.name || "Product"} best frame`}
                        />
                      </figure>

                      {/* Segmented */}
                      <div className="section-head" style={{ padding: "10px" }}>
                        <h3 style={{ margin: 0, fontSize: 16 }}>Segmented</h3>
                        <div className="section-actions">
                          <button
                            className="tiny"
                            onClick={() =>
                              p.segmented_b64
                                ? downloadBase64(p.segmented_b64, `${p.product_id}-segmented.png`, "image/png")
                                : window.open(`${API_BASE}${p.urls?.segmented_image}`, "_blank")
                            }
                          >
                            Download
                          </button>
                        </div>
                      </div>
                      <figure className="hero-image" style={{ marginBottom: 10 }}>
                        <img
                          loading="lazy"
                          src={
                            p.urls?.segmented_image
                              ? `${API_BASE}${p.urls.segmented_image}`
                              : `data:image/png;base64,${p.segmented_b64}`
                          }
                          alt={`${p.name || "Product"} segmented`}
                        />
                      </figure>

                      {/* Enhanced */}
                      <div className="section-head" style={{ padding: "0 10px" }}>
                        <h3 style={{ margin: 0, fontSize: 16 }}>Enhanced Images</h3>
                      </div>
                      <div className="grid" style={{ padding: "0 10px 10px" }}>
                        {(p.urls?.enhanced_images?.length
                          ? p.urls.enhanced_images.map((u, i) => ({
                              src: `${API_BASE}${u}`,
                              name: `${p.product_id}-enhanced-${i + 1}.png`,
                              isUrl: true,
                            }))
                          : (p.enhanced_b64 || []).map((b64, i) => ({
                              src: `data:image/png;base64,${b64}`,
                              name: `${p.product_id}-enhanced-${i + 1}.png`,
                              isUrl: false,
                            }))
                        ).map((img, idx) => (
                          <figure className="grid-item" key={idx}>
                            <img loading="lazy" src={img.src} alt={`Enhanced ${idx + 1}`} />
                            <figcaption>
                              <span>Enhanced {idx + 1}</span>
                              <div className="actions">
                                <button
                                  className="tiny"
                                  onClick={() =>
                                    img.isUrl
                                      ? window.open(img.src, "_blank")
                                      : downloadBase64(
                                          img.src.replace(/^data:image\/png;base64,/, ""),
                                          img.name,
                                          "image/png"
                                        )
                                  }
                                >
                                  Download
                                </button>
                              </div>
                            </figcaption>
                          </figure>
                        ))}
                      </div>
                    </article>
                  ))}
                </div>
              </>
            ) : (
              // Fallback: old single-product layout
              <>
                <ResultSection
                  title="Best Frame"
                  image={
                    result.urls?.best_frame
                      ? `${API_BASE}${result.urls.best_frame}`
                      : `data:image/jpeg;base64,${result.best_frame}`
                  }
                  filename="best-frame.jpg"
                  mime="image/jpeg"
                />
                <ResultSection
                  title="Segmented Image"
                  image={
                    result.urls?.segmented_image
                      ? `${API_BASE}${result.urls.segmented_image}`
                      : `data:image/png;base64,${result.segmented_image}`
                  }
                  filename="segmented.png"
                  mime="image/png"
                />

                <div className="section-head">
                  <h2>Enhanced Images</h2>
                  <p className="muted">High-quality variations generated from the product mask.</p>
                </div>
                <div className="grid">
                  {(result.urls?.enhanced_images?.length
                    ? result.urls.enhanced_images.map((u, i) => ({
                        src: `${API_BASE}${u}`,
                        isUrl: true,
                        name: `enhanced-${i + 1}.png`,
                      }))
                    : (result.enhanced_images || []).map((b64, i) => ({
                        src: `data:image/png;base64,${b64}`,
                        isUrl: false,
                        name: `enhanced-${i + 1}.png`,
                      }))
                  ).map((img, idx) => (
                    <figure className="grid-item" key={idx}>
                      <img loading="lazy" src={img.src} alt={`Enhanced ${idx + 1}`} />
                      <figcaption>
                        <span>Enhanced {idx + 1}</span>
                        <div className="actions">
                          <button
                            className="tiny"
                            onClick={() =>
                              img.isUrl
                                ? window.open(img.src, "_blank")
                                : downloadBase64(
                                    img.src.replace(/^data:image\/png;base64,/, ""),
                                    img.name,
                                    "image/png"
                                  )
                            }
                          >
                            Download
                          </button>
                        </div>
                      </figcaption>
                    </figure>
                  ))}
                </div>
              </>
            )}
          </section>
        )}
      </main>

      <footer className="foot">
        <span className="muted">
          Built for creative teams. Tip: include close-up product shots in your video for better results.
        </span>
      </footer>
    </div>
  );
}

function ResultSection({ title, image, filename, mime }) {
  const download = () => {
    const a = document.createElement("a");
    a.href = image;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };
  return (
    <>
      <div className="section-head">
        <h2>{title}</h2>
        <div className="section-actions">
          <button className="tiny" onClick={download}>Download</button>
        </div>
      </div>
      <figure className="hero-image">
        <img src={image} alt={title} />
      </figure>
    </>
  );
}
