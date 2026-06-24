const API_BASE_URL = "http://127.0.0.1:8000";

export async function predictVideo(file, modelType) {
  const formData = new FormData();
  formData.append("video", file);
  formData.append("model_type", modelType);

  const response = await fetch(`${API_BASE_URL}/predict-video`, {
    method: "POST",
    body: formData,
  });

  return await response.json();
}

export async function resetRealtime(sessionId) {
  const formData = new FormData();
  formData.append("session_id", sessionId);

  const response = await fetch(`${API_BASE_URL}/reset-realtime`, {
    method: "POST",
    body: formData,
  });

  return await response.json();
}

export async function predictFrame(blob, modelType, sessionId) {
  const formData = new FormData();
  formData.append("frame", blob, "frame.jpg");
  formData.append("model_type", modelType);
  formData.append("session_id", sessionId);

  const response = await fetch(`${API_BASE_URL}/predict-frame`, {
    method: "POST",
    body: formData,
  });

  return await response.json();
}