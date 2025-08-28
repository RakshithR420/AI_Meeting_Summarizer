import React, { useState } from "react";

export default function App() {
  const [audioOrVideoFile, setAudioOrVideoFile] = useState(null);
  const [slideFiles, setSlideFiles] = useState([]);
  const [status, setStatus] = useState("");
  const [response, setResponse] = useState(null);
  const [mailStatus, setMailStatus] = useState("");
  const [pptFile, setPptFile] = useState(null);

  // Handle single audio or video file
  const handleAVFileChange = (e) => {
    setAudioOrVideoFile(e.target.files[0]);
  };

  // Handle multiple slide image files
  const handleSlideFilesChange = (e) => {
    setSlideFiles(Array.from(e.target.files));
  };

  // Add PPT file handler
  const handlePptFileChange = (e) => {
    setPptFile(e.target.files[0]);
  };

  const handleUpload = async () => {
    if (!audioOrVideoFile && slideFiles.length === 0 && !pptFile) {
      alert("Please select an audio/video file, slide images, or a PPT to upload.");
      return;
    }

    const formData = new FormData();

    if (audioOrVideoFile) {
      const fileType = audioOrVideoFile.type.startsWith("video/") ? "video" : "audio";
      formData.append(fileType, audioOrVideoFile);
    }

    if (pptFile) {
      formData.append("ppt", pptFile);
    }

    try {
      setStatus("Uploading...");
      const res = await fetch("http://localhost:5000/upload", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) throw new Error("Upload failed");
      const data = await res.json();
      setResponse(data);
      console.log("Response:", data);
      setStatus("✅ Upload complete!");
    } catch (err) {
      setStatus(`❌ Error: ${err.message}`);
    }
  };

  const renderSegmentSummary = (summaryText, idx) => {
    const lines = summaryText.split("\n").filter(Boolean);
    let heading = null;
    let body = null;

    if (lines[0].startsWith("### ")) {
      heading = lines[0].replace("### ", "").trim();
      body = lines.slice(1).join("\n");
    } else {
      heading = lines[0].trim();
      body = lines.slice(1).join("\n");
    }

    return (
      <div
        key={idx}
        className="border border-blue-400 rounded-md p-4 mb-4 shadow-sm bg-white"
      >
        <h3 className="text-xl font-semibold mb-2 text-blue-700">{heading}</h3>
        <p className="whitespace-pre-wrap text-gray-700">{body}</p>
      </div>
    );
  };

  // Extract action items from segment summaries, ignoring headings like "Summary" or "Reminders"
  const extractActionItems = () => {
    if (!response || !response.segment_summaries) return {};
    const actionItems = {};
    response.segment_summaries.forEach((seg) => {
      const matches = seg.match(/^([A-Z][a-z]+):\s*(.+)$/gm);
      if (matches) {
        matches.forEach((line) => {
          const [name, ...rest] = line.split(":");
          if (["Summary", "Reminders"].includes(name.trim())) return;
          if (!actionItems[name]) actionItems[name] = [];
          actionItems[name].push(rest.join(":").trim());
        });
      }
    });
    return actionItems;
  };

  const handleSendMail = async () => {
    const actionItems = extractActionItems();
    if (!Object.keys(actionItems).length) {
      setMailStatus("No action items found to send.");
      return;
    }
    setMailStatus("Sending...");
    try {
      const res = await fetch("http://localhost:5000/send_action_items", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action_items: actionItems }),
      });
      const data = await res.json();
      if (data.errors && data.errors.length > 0) {
        setMailStatus(`Some errors: ${JSON.stringify(data.errors)}`);
      } else {
        setMailStatus("✅ Action items sent!");
      }
    } catch (err) {
      setMailStatus(`❌ Error: ${err.message}`);
    }
  };

  return (
    <div className="flex items-center justify-center min-h-screen bg-gray-100 p-4">
      <div className="bg-white rounded-2xl shadow-lg p-8 w-full max-w-4xl overflow-auto">
        <h1 className="text-3xl font-bold text-center mb-6 text-gray-900">
          AI Meeting Summarizer
        </h1>

        {/* Audio or Video Upload */}
        <label className="block mb-4">
          <span className="text-gray-700 font-semibold">Upload Audio or Video</span>
          <input
            type="file"
            accept="audio/*,video/*"
            onChange={handleAVFileChange}
            className="mt-2"
          />
          {audioOrVideoFile && <p className="mt-1 text-gray-600">{audioOrVideoFile.name}</p>}
        </label>



        {/* PPT Upload */}
        <label className="block mb-6">
          <span className="text-gray-700 font-semibold">Upload PPT File</span>
          <input
            type="file"
            accept=".ppt,.pptx"
            onChange={handlePptFileChange}
            className="mt-2"
          />
          {pptFile && <p className="mt-1 text-gray-600">{pptFile.name}</p>}
        </label>

        <button
          onClick={handleUpload}
          className="w-full bg-blue-600 hover:bg-blue-700 text-white py-3 rounded-lg transition font-semibold mb-8"
        >
          Upload
        </button>

        {status && (
          <p
            className={`mt-4 text-center ${status.includes("Error") ? "text-red-600" : "text-green-700"
              }`}
          >
            {status}
          </p>
        )}

        {response && (
          <>
            <section className="mb-8">
              <h2 className="text-2xl font-bold mb-4 border-b-2 border-blue-500 pb-2 text-gray-800">
                Overall Summary
              </h2>
              <p className="text-gray-700 whitespace-pre-wrap">
                {response.summary || "No summary available."}
              </p>
            </section>

            <section className="mb-8 max-h-[40vh] overflow-y-auto">
              <h2 className="text-2xl font-bold mb-4 border-b-2 border-blue-500 pb-2 text-gray-800">
                Segment Summaries
              </h2>
              {response.segment_summaries && response.segment_summaries.length > 0 ? (
                response.segment_summaries.map((segment, idx) =>
                  renderSegmentSummary(segment, idx)
                )
              ) : (
                <p className="text-gray-600 italic">No segment summaries available.</p>
              )}
            </section>

            {(response.flowcharts?.length || response.wordcloud || response.ner_graph) && (
              <section className="mb-8">
                <h2 className="text-2xl font-bold mb-4 border-b-2 border-blue-500 pb-2 text-gray-800">
                  Visualizations
                </h2>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                  {response.flowcharts?.map((imgPath, idx) => (
                    <div key={idx} className="border rounded-md p-2 bg-white shadow-sm">
                      <img
                        src={`http://localhost:5000/results/${imgPath}`}
                        alt={`Flowchart ${idx + 1}`}
                        className="w-full h-auto rounded"
                      />
                      <p className="text-center mt-2 text-sm text-gray-600">Flowchart {idx + 1}</p>
                    </div>
                  ))}

                  {response.wordcloud && (
                    <div className="border rounded-md p-2 bg-white shadow-sm">
                      <img
                        src={`http://localhost:5000/results/${response.wordcloud}`}
                        alt="Wordcloud"
                        className="w-full h-auto rounded"
                      />
                      <p className="text-center mt-2 text-sm text-gray-600">Wordcloud</p>
                    </div>
                  )}

                  {response.ner_graph && (
                    <div className="border rounded-md p-2 bg-white shadow-sm">
                      <img
                        src={`http://localhost:5000/results/${response.ner_graph}`}
                        alt="NER Graph"
                        className="w-full h-auto rounded"
                      />
                      <p className="text-center mt-2 text-sm text-gray-600">NER Graph</p>
                    </div>
                  )}
                </div>
              </section>
            )}

            <section className="mb-8">
              <button
                onClick={handleSendMail}
                className="w-full bg-green-600 hover:bg-green-700 text-white py-3 rounded-lg transition font-semibold mb-2"
              >
                Send Action Items via Email
              </button>
              {mailStatus && (
                <p className="mt-2 text-center text-blue-700">{mailStatus}</p>
              )}
            </section>
          </>
        )}
      </div>
    </div>
  );
}
