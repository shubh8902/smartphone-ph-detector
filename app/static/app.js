(() => {
  "use strict";

  const elements = {
    cameraButton: document.querySelector("#cameraButton"),
    uploadButton: document.querySelector("#uploadButton"),
    imageInput: document.querySelector("#imageInput"),
    video: document.querySelector("#cameraVideo"),
    canvas: document.querySelector("#captureCanvas"),
    imagePreview: document.querySelector("#imagePreview"),
    emptyPreview: document.querySelector("#emptyPreview"),
    previewFrame: document.querySelector("#previewFrame"),
    cameraTip: document.querySelector("#cameraTip"),
    captureStatus: document.querySelector("#captureStatus"),
    cameraMessage: document.querySelector("#cameraMessage"),
    liveActions: document.querySelector("#liveActions"),
    captureButton: document.querySelector("#captureButton"),
    captureActions: document.querySelector("#captureActions"),
    retakeButton: document.querySelector("#retakeButton"),
    capturedAnalyzeButton: document.querySelector("#capturedAnalyzeButton"),
    analyzeButton: document.querySelector("#analyzeButton"),
    changeImageButton: document.querySelector("#changeImageButton"),
    resultIdle: document.querySelector("#resultIdle"),
    resultPanel: document.querySelector("#resultPanel"),
    loadingState: document.querySelector("#loadingState"),
    resultContent: document.querySelector("#resultContent"),
    predictionValue: document.querySelector("#predictionValue"),
    estimatedRange: document.querySelector("#estimatedRange"),
    confidencePill: document.querySelector("#confidencePill"),
    confidenceLabel: document.querySelector("#confidenceLabel"),
    confidenceScore: document.querySelector("#confidenceScore"),
    confidenceMeaning: document.querySelector("#confidenceMeaning"),
    qualitySummary: document.querySelector("#qualitySummary"),
    qualityWarnings: document.querySelector("#qualityWarnings"),
    qualityScore: document.querySelector("#qualityScore"),
    scaleMarker: document.querySelector("#scaleMarker"),
    markerLabel: document.querySelector("#markerLabel"),
    phScale: document.querySelector("#phScale"),
    anotherButton: document.querySelector("#anotherButton"),
    toast: document.querySelector("#toast"),
  };

  const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
  const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
  const cameraDeviceQuery = window.matchMedia(
    "(max-width: 800px), (pointer: coarse)",
  );
  const canRequestCamera = Boolean(
    window.isSecureContext &&
      navigator.mediaDevices &&
      typeof navigator.mediaDevices.getUserMedia === "function",
  );

  let activeStream = null;
  let selectedFile = null;
  let previewUrl = null;
  let toastTimeout = null;
  let busy = false;
  let cameraRequestId = 0;

  function showToast(message) {
    window.clearTimeout(toastTimeout);
    elements.toast.textContent = message;
    elements.toast.hidden = false;
    toastTimeout = window.setTimeout(() => {
      elements.toast.hidden = true;
    }, 5000);
  }

  function stopCamera() {
    cameraRequestId += 1;
    if (activeStream) {
      activeStream.getTracks().forEach((track) => track.stop());
      activeStream = null;
    }
    elements.video.srcObject = null;
    elements.previewFrame.classList.remove("is-live");
    elements.cameraTip.hidden = true;
    elements.liveActions.hidden = true;
  }

  function releasePreviewUrl() {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
  }

  function hideResult() {
    elements.resultContent.hidden = true;
    elements.loadingState.hidden = true;
    elements.resultIdle.hidden = false;
  }

  function clearSelection() {
    stopCamera();
    releasePreviewUrl();
    selectedFile = null;
    elements.imageInput.value = "";
    elements.video.hidden = true;
    elements.imagePreview.hidden = true;
    elements.emptyPreview.hidden = false;
    elements.captureStatus.hidden = true;
    elements.liveActions.hidden = true;
    elements.captureActions.hidden = true;
    elements.analyzeButton.hidden = true;
    elements.analyzeButton.disabled = true;
    elements.changeImageButton.hidden = true;
    elements.cameraButton.hidden = !cameraDeviceQuery.matches;
    elements.uploadButton.hidden = false;
    elements.cameraMessage.hidden = true;
    elements.previewFrame.classList.remove("has-image", "is-live");
    hideResult();
  }

  function showImagePreview(file) {
    stopCamera();
    releasePreviewUrl();
    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    elements.imagePreview.src = previewUrl;
    elements.imagePreview.hidden = false;
    elements.video.hidden = true;
    elements.emptyPreview.hidden = true;
    elements.captureStatus.hidden = true;
    elements.liveActions.hidden = true;
    elements.captureActions.hidden = true;
    elements.cameraButton.hidden = true;
    elements.uploadButton.hidden = true;
    elements.analyzeButton.hidden = false;
    elements.analyzeButton.disabled = false;
    elements.changeImageButton.hidden = false;
    elements.previewFrame.classList.add("has-image");
    elements.cameraMessage.hidden = true;
    hideResult();
  }

  async function startCamera() {
    elements.cameraMessage.hidden = true;
    if (!canRequestCamera) {
      elements.video.hidden = true;
      elements.liveActions.hidden = true;
      elements.captureActions.hidden = true;
      elements.uploadButton.hidden = false;
      elements.cameraMessage.textContent =
        "Camera access is unavailable here. You can upload an image instead.";
      elements.cameraMessage.hidden = false;
      elements.uploadButton.focus();
      return;
    }

    stopCamera();
    selectedFile = null;
    releasePreviewUrl();
    elements.imagePreview.hidden = true;
    elements.emptyPreview.hidden = false;
    elements.captureStatus.hidden = true;
    elements.captureActions.hidden = true;
    elements.analyzeButton.hidden = true;
    elements.changeImageButton.hidden = true;
    elements.uploadButton.hidden = false;
    elements.previewFrame.classList.remove("has-image");
    hideResult();
    const requestId = ++cameraRequestId;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280, max: 1920 },
          height: { ideal: 720, max: 1080 },
        },
      });
      if (requestId !== cameraRequestId) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      activeStream = stream;
      stream.getVideoTracks().forEach((track) => {
        track.addEventListener(
          "ended",
          () => {
            if (activeStream === stream) {
              stopCamera();
              elements.video.hidden = true;
              elements.emptyPreview.hidden = false;
              elements.cameraButton.hidden = !cameraDeviceQuery.matches;
              elements.uploadButton.hidden = false;
              elements.cameraMessage.textContent =
                "The camera stopped unexpectedly. You can upload an image instead.";
              elements.cameraMessage.hidden = false;
            }
          },
          { once: true },
        );
      });
      elements.video.srcObject = activeStream;
      elements.video.hidden = false;
      elements.imagePreview.hidden = true;
      elements.emptyPreview.hidden = true;
      elements.previewFrame.classList.add("is-live");
      elements.cameraTip.hidden = false;
      elements.captureStatus.hidden = true;
      elements.liveActions.hidden = false;
      elements.captureActions.hidden = true;
      elements.cameraButton.hidden = true;
      elements.uploadButton.hidden = false;
      elements.analyzeButton.hidden = true;
      elements.changeImageButton.hidden = true;
      hideResult();
      await elements.video.play();
    } catch (error) {
      if (requestId !== cameraRequestId) return;
      stopCamera();
      elements.video.hidden = true;
      elements.liveActions.hidden = true;
      elements.emptyPreview.hidden = false;
      elements.cameraButton.hidden = !cameraDeviceQuery.matches;
      elements.uploadButton.hidden = false;
      elements.cameraMessage.textContent = cameraErrorMessage(error);
      elements.cameraMessage.hidden = false;
      elements.uploadButton.focus();
    }
  }

  function cameraErrorMessage(error) {
    switch (error && error.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
      case "SecurityError":
        return "Camera permission was not granted or this page is not secure. You can upload an image instead.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No usable camera was found. You can upload an image instead.";
      case "NotReadableError":
      case "TrackStartError":
        return "The camera is busy or unavailable. Close other camera apps or upload an image instead.";
      case "OverconstrainedError":
      case "ConstraintNotSatisfiedError":
        return "This camera cannot meet the requested settings. Try again or upload an image instead.";
      case "AbortError":
        return "Camera startup was interrupted. You can try again or upload an image instead.";
      case "TypeError":
      case "NotSupportedError":
        return "Camera access is not supported by this browser or connection. You can upload an image instead.";
      default:
        return "Could not open the camera. You can upload an image instead.";
    }
  }

  function captureFrame() {
    if (!activeStream || !elements.video.videoWidth || !elements.video.videoHeight) {
      showToast("The camera is not ready yet. Please wait a moment and try again.");
      return;
    }

    const width = elements.video.videoWidth;
    const height = elements.video.videoHeight;
    elements.canvas.width = width;
    elements.canvas.height = height;
    const context = elements.canvas.getContext("2d");
    if (!context) {
      showToast("Could not capture the frame. Please upload an image instead.");
      return;
    }

    context.drawImage(elements.video, 0, 0, width, height);
    elements.canvas.toBlob(
      (blob) => {
        if (!blob) {
          showToast("Could not capture the frame. Please try again.");
          return;
        }
        const capturedFile = createUploadFile(blob, "camera-capture.png", "image/png");
        stopCamera();
        showImagePreview(capturedFile);
        elements.captureStatus.hidden = false;
        elements.captureActions.hidden = false;
        elements.analyzeButton.hidden = true;
      },
      "image/png",
    );
  }

  function validateSelectedFile(file) {
    if (!file) return false;
    if (!ALLOWED_TYPES.has(file.type)) {
      showToast("Choose a JPEG, PNG, or WebP image.");
      return false;
    }
    if (file.size > MAX_IMAGE_BYTES) {
      showToast("This image exceeds the 10 MB upload limit. Choose a smaller image.");
      return false;
    }
    return true;
  }

  function createUploadFile(blob, name, type) {
    if (typeof File === "function") {
      return new File([blob], name, { type, lastModified: Date.now() });
    }
    const fallback = new Blob([blob], { type });
    fallback.name = name;
    return fallback;
  }

  function handleSelectedFile(file) {
    if (!file || busy) return;
    if (!validateSelectedFile(file)) {
      elements.imageInput.value = "";
      return;
    }

    showImagePreview(file);
  }

  async function analyzeSelectedImage() {
    if (!selectedFile || busy) return;
    if (!validateSelectedFile(selectedFile)) return;

    busy = true;
    stopCamera();
    elements.analyzeButton.disabled = true;
    elements.capturedAnalyzeButton.disabled = true;
    elements.retakeButton.disabled = true;
    elements.resultIdle.hidden = true;
    elements.resultContent.hidden = true;
    elements.loadingState.hidden = false;
    elements.resultPanel.setAttribute("aria-busy", "true");

    const form = new FormData();
    form.append("file", selectedFile, selectedFile.name || "pH-strip.jpg");

    try {
      const response = await fetch("/predict", {
        method: "POST",
        body: form,
        headers: { Accept: "application/json" },
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        if (payload.quality_status) {
          const qualityScore = Number(payload.quality_score);
          const scoreText = Number.isFinite(qualityScore)
            ? ` Image quality: ${payload.quality_status} (${qualityScore.toFixed(0)}/100).`
            : "";
          elements.cameraMessage.textContent = `${payload.detail || "Image quality is unsuitable for analysis."}${scoreText}`;
          elements.cameraMessage.hidden = false;
          elements.loadingState.hidden = true;
          elements.resultIdle.hidden = false;
        }
        throw new Error(
          typeof payload.detail === "string"
            ? payload.detail
            : "Could not analyze this image. Please try another one.",
        );
      }
      renderResult(payload);
    } catch (error) {
      elements.loadingState.hidden = true;
      elements.resultIdle.hidden = false;
      showToast(
        error instanceof TypeError
          ? "Could not reach the pH detector. Check your connection and try again."
          : error.message || "Analysis failed. Please try again.",
      );
    } finally {
      busy = false;
      elements.resultPanel.setAttribute("aria-busy", "false");
      elements.analyzeButton.disabled = false;
      elements.capturedAnalyzeButton.disabled = false;
      elements.retakeButton.disabled = false;
    }
  }

  function renderResult(result) {
    const prediction = Number(result.prediction);
    const lower = Number(result.lower_bound);
    const upper = Number(result.upper_bound);
    const score = Number(result.confidence_score);
    if (![prediction, lower, upper, score].every(Number.isFinite)) {
      throw new Error("The server returned an invalid result. Please try again.");
    }

    elements.predictionValue.textContent = prediction.toFixed(2);
    elements.estimatedRange.textContent = `${lower.toFixed(2)} – ${upper.toFixed(2)}`;
    elements.confidenceScore.textContent = `${score.toFixed(1)}/100`;
    elements.confidenceLabel.textContent = result.confidence_label || "Estimate";
    elements.confidenceMeaning.textContent =
      result.confidence_score_meaning ||
      "Historical quality score for predictions with similar model variability.";

    const qualityScore = Number(result.quality_score);
    if (
      !["good", "acceptable"].includes(result.quality_status) ||
      !Number.isFinite(qualityScore) ||
      qualityScore < 0 ||
      qualityScore > 100
    ) {
      throw new Error("The server returned invalid image-quality information.");
    }
    const qualityWarnings = Array.isArray(result.warnings)
      ? result.warnings.filter((warning) => typeof warning === "string")
      : [];
    elements.qualityWarnings.textContent =
      qualityWarnings.join(" ") ||
      "No image-quality concerns detected. This is separate from prediction confidence.";
    elements.qualityScore.textContent =
      `${result.quality_status === "good" ? "Good" : "Acceptable"} · ${qualityScore.toFixed(0)}/100`;
    elements.qualitySummary.dataset.status = result.quality_status;

    const level = String(result.confidence_label || "").toLowerCase();
    elements.confidencePill.dataset.level = level;
    elements.markerLabel.textContent = prediction.toFixed(2);
    const boundedPosition = Math.min(100, Math.max(0, (prediction / 14) * 100));
    elements.scaleMarker.style.left = `${boundedPosition}%`;
    elements.phScale.setAttribute(
      "aria-label",
      `pH scale from 0 to 14, with estimated pH ${prediction.toFixed(2)} marked`,
    );

    elements.loadingState.hidden = true;
    elements.resultIdle.hidden = true;
    elements.resultContent.hidden = false;
    elements.resultPanel?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
  }

  elements.cameraButton.addEventListener("click", startCamera);
  elements.uploadButton.addEventListener("click", () => elements.imageInput.click());
  elements.imageInput.addEventListener("change", (event) => {
    const [file] = event.currentTarget.files || [];
    if (file) void handleSelectedFile(file);
    else event.currentTarget.value = "";
  });
  elements.captureButton.addEventListener("click", captureFrame);
  elements.retakeButton.addEventListener("click", startCamera);
  elements.capturedAnalyzeButton.addEventListener("click", analyzeSelectedImage);
  elements.analyzeButton.addEventListener("click", analyzeSelectedImage);
  elements.changeImageButton.addEventListener("click", () => elements.imageInput.click());
  elements.anotherButton.addEventListener("click", clearSelection);

  window.addEventListener("pagehide", () => {
    stopCamera();
    releasePreviewUrl();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && activeStream) {
      stopCamera();
      elements.video.hidden = true;
      elements.emptyPreview.hidden = false;
      elements.cameraButton.hidden = !cameraDeviceQuery.matches;
      elements.uploadButton.hidden = false;
      elements.cameraMessage.textContent =
        "Camera paused when this page was left. Start the camera again or upload an image.";
      elements.cameraMessage.hidden = false;
    }
  });

  if (!cameraDeviceQuery.matches) {
    elements.cameraButton.hidden = true;
  } else {
    elements.cameraButton.hidden = false;
  }
  const updateCameraVisibility = (event) => {
    if (!selectedFile && !activeStream) {
      elements.cameraButton.hidden = !event.matches;
    }
  };
  if (typeof cameraDeviceQuery.addEventListener === "function") {
    cameraDeviceQuery.addEventListener("change", updateCameraVisibility);
  } else {
    cameraDeviceQuery.addListener(updateCameraVisibility);
  }
})();
