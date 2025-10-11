// frontend/pages/_app.js
import "../styles/ai-imagery.css";   // ← add this line
// If you already have globals.css, keep it too:
// import "../styles/globals.css";

export default function MyApp({ Component, pageProps }) {
  return <Component {...pageProps} />;
}
