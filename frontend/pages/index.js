import { useState, useEffect } from "react";

export default function Home() {
  const [prompt, setPrompt] = useState("");
  const [messages, setMessages] = useState([
    { type: "bot", text: "Hello! Enter your prompt to generate music 🎵" },
  ]);
  const [loading, setLoading] = useState(false);
  const [statusText, setStatusText] = useState("");

  const statusMessages = [
    "Building your music...",
    "Harmonizing instruments...",
    "Composing the beats...",
    "Almost there 🎶",
  ];

  useEffect(() => {
    let interval;
    if (loading) {
      let i = 0;
      interval = setInterval(() => {
        setStatusText(statusMessages[i % statusMessages.length]);
        i++;
      }, 1000);
    } else {
      setStatusText("");
    }
    return () => clearInterval(interval);
  }, [loading]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!prompt.trim()) return;

    // Show user message
    setMessages((prev) => [...prev, { type: "user", text: prompt }]);
    setLoading(true);

    try {
      // Call the Vercel API route instead of directly hitting the backend
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt }),
      });

      if (!res.ok) throw new Error("Backend error");

      const data = await res.json();

      // Append bot response
      setMessages((prev) => [
        ...prev,
        { type: "bot", text: data.result || data.message || "No response" },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { type: "bot", text: "Error: " + err.message },
      ]);
    } finally {
      setLoading(false);
      setPrompt("");
    }
  };


  return (
    <div style={styles.container}>
      <div style={styles.chatBox}>
        {messages.map((msg, idx) => (
          <div
            key={idx}
            style={{
              ...styles.message,
              alignSelf: msg.type === "user" ? "flex-end" : "flex-start",
              backgroundColor: msg.type === "user" ? "#0070f3" : "#e0e0e0",
              color: msg.type === "user" ? "white" : "black",
            }}
          >
            {msg.text}
          </div>
        ))}
        {loading && (
          <div style={{ ...styles.message, backgroundColor: "#f0c040" }}>
            {statusText}
          </div>
        )}
      </div>
      <form onSubmit={handleSubmit} style={styles.form}>
        <input
          type="text"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder="Enter your music prompt..."
          style={styles.input}
          disabled={loading}
          required
        />
        <button type="submit" style={styles.button} disabled={loading}>
          {loading ? "Generating..." : "Send"}
        </button>
      </form>
    </div>
  );
}

const styles = {
  container: {
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    height: "100vh",
    fontFamily: "Arial, sans-serif",
    backgroundColor: "#fafafa",
    padding: "20px",
  },
  chatBox: {
    display: "flex",
    flexDirection: "column",
    width: "100%",
    maxWidth: "600px",
    height: "60vh",
    border: "1px solid #ccc",
    borderRadius: "10px",
    padding: "10px",
    overflowY: "scroll",
    marginBottom: "20px",
    backgroundColor: "#fff",
  },
  message: {
    padding: "10px 15px",
    borderRadius: "15px",
    marginBottom: "10px",
    maxWidth: "70%",
  },
  form: {
    display: "flex",
    width: "100%",
    maxWidth: "600px",
  },
  input: {
    flex: 1,
    padding: "10px",
    fontSize: "16px",
    borderRadius: "10px 0 0 10px",
    border: "1px solid #ccc",
    outline: "none",
  },
  button: {
    padding: "10px 20px",
    fontSize: "16px",
    borderRadius: "0 10px 10px 0",
    border: "none",
    cursor: "pointer",
    backgroundColor: "#0070f3",
    color: "white",
  },
};
