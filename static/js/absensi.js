  let tipe = "masuk";
  let _pendingImage = null, _pendingLoc = null, _selectedShiftId = null, _pendingFaceData = null;
  let uploadedDataUrl = null, stream = null, currentFacing = "user";
  const LOC_READY = new Promise(res => { function _set(v) { if (v !== null) { currentLocation = v; res(v); } } Object.defineProperty(window, '_setLocReady', { get() { return _set; } }); });
  let currentLocation = null;
  let currentCoords = null;
  const isMobile = /Android|iPhone|iPad|iPod|CrOS/i.test(navigator.userAgent) ||
                   (/Macintosh/i.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
  const HARI  = ["Minggu","Senin","Selasa","Rabu","Kamis","Jumat","Sabtu"];
  const BULAN = ["Januari","Februari","Maret","April","Mei","Juni","Juli","Agustus","September","Oktober","November","Desember"];

  /* Sound notifikasi saat absen sukses */
  const successSound = new Audio("/static/sound/success.mp3");
  successSound.preload = "auto";
  function playSuccessSound() {
    try {
      successSound.currentTime = 0;
      successSound.play().catch(err => console.warn("Gagal memutar suara sukses:", err));
    } catch (err) {
      console.warn("Gagal memutar suara sukses:", err);
    }
  }

  function updateClock() {
    const now = new Date();
    document.getElementById("clock").textContent = now.toTimeString().slice(0,8);
    document.getElementById("date-sub").textContent =
      HARI[now.getDay()] + ", " + now.getDate() + " " + BULAN[now.getMonth()] + " " + now.getFullYear();
  }
  updateClock(); setInterval(updateClock, 1000);

  /* Location */
  function setLocBar(state, text) {
    const bar = document.getElementById("loc-bar");
    const sp  = document.getElementById("loc-spinner");
    bar.className = "loc-bar " + state;
    if (state === "loc-loading") {
      bar.innerHTML = `<div class="loc-spinner" id="loc-spinner"></div><span class="loc-text">${text}</span>`;
    } else {
      const icon = state === "loc-ready" ? "bi-geo-alt-fill" : "bi-geo-alt";
      bar.innerHTML = `<span class="loc-icon"><i class="bi ${icon}" style="font-size:14px;"></i></span><span class="loc-text">${escHtml(text)}</span>`;
    }
  }

  /** Ubah string koordinat mentah atau hasil format parsial jadi teks terbaca. */
  function formatCoordLocation(raw) {
    if (!raw) return null;
    const s = String(raw).trim();

    // Kasus 1: sudah berbentuk (Lintang -7.31268, Bujur 112.70607) — ekstrak angka
    const alreadyFormatted = s.match(/^\((Lintang\s+)(-?\d+\.?\d*)(\s*,\s*)(Bujur\s+)(-?\d+\.?\d*)\)$/);
    if (alreadyFormatted) {
      const lat = parseFloat(alreadyFormatted[2]); const lon = parseFloat(alreadyFormatted[5]);
      if (isNaN(lat) || isNaN(lon)) return raw;
      const fmt = v => Math.abs(v) % 1 === 0 ? Math.abs(Math.round(v)) : Math.abs(v).toFixed(5).replace(/0+$/, "").replace(/\.$/, "");
      return `(${fmt(lat)} LS, ${fmt(lon)} BT)`;
    }

    // Kasus 2: koordinat mentah "-7.31268, 112.70607"
    const m = s.match(/^-?\d+\.?\d*\s*,\s*-?\d+\.?\d*$/);
    if (!m) return raw;
    const parts = s.split(",").map(p => p.trim());
    if (parts.length !== 2) return raw;
    const lat = parseFloat(parts[0]); const lon = parseFloat(parts[1]);
    if (isNaN(lat) || isNaN(lon)) return raw;
    const fmt = v => Math.abs(v) % 1 === 0 ? Math.abs(Math.round(v)) : Math.abs(v).toFixed(5).replace(/0+$/, "").replace(/\.$/, "");
    return `(${fmt(lat)} Lintang, ${fmt(lon)} Bujur)`;
  }

  async function reverseGeocode(lat, lon) {
    try {
      const r = await fetch(`https://nominatim.openstreetmap.org/reverse?lat=${lat}&lon=${lon}&format=json&addressdetails=1`,
        { headers:{"Accept-Language":"id","User-Agent":"AbsensiApp/1.0"}, signal: AbortSignal.timeout(8000) });
      if (!r.ok) throw new Error("HTTP " + r.status);
      const d = await r.json(); const a = d.address || {};
      const roadRaw = a.road || a.pedestrian || a.footway || a.path || "";
      let jalan = roadRaw;
      if (jalan && !/^(jl\.?|jalan|gg\.?|gang)\s/i.test(jalan)) jalan = "Jl. " + jalan;
      if (a.house_number && jalan) jalan += " No." + a.house_number;
      if (!jalan && a.municipality) jalan = "Jl. " + a.municipality;
      const kel = a.suburb || a.quarter || a.neighbourhood || a.village || "";
      const rawKec = a.city_district || a.district || a.municipality || "";
      const kec = rawKec ? (rawKec.toLowerCase().startsWith("kec") ? rawKec : "Kec. " + rawKec) : "";
      let kabkota = "";
      if (a.county) kabkota = /^(kabupaten|kota)/i.test(a.county) ? a.county : "Kabupaten " + a.county;
      else if (a.city) kabkota = /^(kabupaten|kota)/i.test(a.city) ? a.city : "Kota " + a.city;
      const parts = [jalan, kel, kec, kabkota, a.state, a.postcode].map(s=>(s||"").trim()).filter(Boolean);
      currentLocation = parts.length ? parts.join(", ") : (d.display_name || `${lat.toFixed(5)}, ${lon.toFixed(5)}`);
      setLocBar("loc-ready", currentLocation);
    } catch {
      // Reverse geocoding gagal — jangan kirim koordinat mentah, ubah jadi teks.
      currentLocation = formatCoordLocation(`${lat.toFixed(5)}, ${lon.toFixed(5)}`);
      setLocBar("loc-ready", currentLocation);
    }
  }

  let locationBlocked = false;

  function startLocation() {
    if (!navigator.geolocation) {
      locationBlocked = true;
      setLocBar("loc-error", "Geolocation tidak didukung di browser ini");
      document.getElementById("btn-scan").disabled = true;
      return;
    }
    setLocBar("loc-loading", "Mendapatkan lokasi…");
    navigator.geolocation.getCurrentPosition(
      p => {
        locationBlocked = false;
        currentCoords = { lat: p.coords.latitude, lon: p.coords.longitude };
        document.getElementById("btn-scan").disabled = false;
        reverseGeocode(p.coords.latitude, p.coords.longitude);
        window._setLocReady(currentLocation);
      },
      e => {
        locationBlocked = true;
        currentLocation = false;
        currentCoords = null;
        document.getElementById("btn-scan").disabled = true;
        const msgs = {
          1: "⚠️ Izin lokasi ditolak! Aktifkan permission lokasi di browser lalu refresh halaman.",
          2: "Lokasi tidak dapat ditentukan. Pastikan GPS aktif.",
          3: "Timeout mendapatkan lokasi. Coba refresh halaman."
        };
        setLocBar("loc-error", msgs[e.code] || "Gagal mendapatkan lokasi");
        setStatus("error", "bi-geo-alt-fill",
          "Lokasi tidak tersedia",
          e.code === 1
            ? "Aktifkan izin lokasi di browser → refresh halaman untuk bisa absen."
            : "Pastikan GPS aktif dan izin lokasi diberikan."
        );
      },
      { enableHighAccuracy: true, timeout: 12000, maximumAge: 60000 }
    );
  }
  startLocation();

  /* Camera */
  let previewMirrored = false;
  function applyMirror() {
    document.getElementById("video").style.transform = previewMirrored ? "scaleX(-1)" : "";
  }
  function toggleMirror() { previewMirrored = !previewMirrored; applyMirror(); }

  async function startCamera(facing) {
    if (stream) stream.getTracks().forEach(t => t.stop());
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width:{ideal:1280}, height:{ideal:720} } });
      const vid = document.getElementById("video");
      vid.srcObject = stream; try { await vid.play(); } catch(_){}
      /* Preview kamera depan hampir selalu tampil mirror (browser/HP maupun
         webcam desktop), sedangkan frame yang di-capture (ctx.drawImage)
         TIDAK mirror. Default: flip preview agar sesuai foto hasil scan.
         Tombol Mirror bisa menimpa manual. */
      previewMirrored = facing === "user";
      applyMirror();
      currentFacing = facing;
      document.getElementById("cam-label").textContent = facing === "user" ? "Kamera depan aktif" : "Kamera belakang aktif";
      if (isMobile) document.getElementById("btn-switch").style.display = "inline-flex";
    } catch(err) { showFallback(err); }
  }

  function showFallback(err) {
    const needsHttps = location.protocol !== "https:" && location.hostname !== "localhost";
    if (needsHttps) document.getElementById("cam-warning").style.display = "flex";
    document.getElementById("cam-wrap").style.display = "none";
    document.getElementById("cam-fallback").classList.add("show");
    document.getElementById("cam-label").textContent = "Mode upload foto";
    document.getElementById("btn-scan").innerHTML = '<i class="bi bi-upload" style="font-size:17px;"></i> Scan Foto';
    setStatus("warning","bi-exclamation-triangle","Kamera tidak tersedia", needsHttps ? "Gunakan HTTPS atau pilih foto" : "Izin kamera ditolak – pilih foto");
  }

  function switchCamera() { startCamera(currentFacing === "user" ? "environment" : "user"); }

  /* Auto-scan + beep */
  const AUTO_KEY = "absensi_autoscan";
  let autoScan = localStorage.getItem(AUTO_KEY) !== "0";
  let _autoBusy = false;
  let _beepCtx = null;

  function updateAutoBtn() {
    const b = document.getElementById("btn-autoscan");
    if (!b) return;
    b.innerHTML = `<i class="bi bi-radar"></i> Auto: ${autoScan ? "ON" : "OFF"}`;
    b.style.opacity = autoScan ? "1" : ".55";
  }
  function toggleAutoScan() {
    autoScan = !autoScan;
    localStorage.setItem(AUTO_KEY, autoScan ? "1" : "0");
    updateAutoBtn();
  }
  function unlockAudio() {
    if (!_beepCtx) {
      try { _beepCtx = new (window.AudioContext || window.webkitAudioContext)(); } catch (_) { return; }
    }
    if (_beepCtx.state === "suspended") _beepCtx.resume().catch(() => {});
  }
  document.addEventListener("pointerdown", unlockAudio);
  document.addEventListener("keydown", unlockAudio);
  function beepRecognized() {
    unlockAudio();
    if (!_beepCtx) return;
    try {
      const t = _beepCtx.currentTime;
      const osc = _beepCtx.createOscillator(), gain = _beepCtx.createGain();
      osc.type = "sine"; osc.frequency.value = 880;
      gain.gain.setValueAtTime(0.25, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.25);
      osc.connect(gain); gain.connect(_beepCtx.destination);
      osc.start(t); osc.stop(t + 0.25);
    } catch (_) {}
  }
  function autoScanBlocked() {
    if (!autoScan || _autoBusy || locationBlocked || !currentLocation || uploadedDataUrl) return true;
    if (document.getElementById("cam-fallback").classList.contains("show")) return true;
    if (document.getElementById("shift-modal").classList.contains("show")) return true;
    if (document.getElementById("absen-popup-backdrop").classList.contains("show")) return true;
    if (document.getElementById("btn-scan").disabled) return true;
    const v = document.getElementById("video");
    return !v.srcObject || v.readyState < 2 || document.getElementById("result-img").style.display === "block";
  }
  function captureAutoFrame() {
    const v = document.getElementById("video");
    const c = document.createElement("canvas");
    c.width = 400;
    c.height = Math.round(400 * (v.videoHeight || 480) / (v.videoWidth || 640));
    const ctx = c.getContext("2d");
    if (currentFacing === "user") { ctx.translate(c.width, 0); ctx.scale(-1, 1); }
    ctx.drawImage(v, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.7);
  }
  async function autoScanTick() {
    if (autoScanBlocked()) return;
    _autoBusy = true;
    try {
      const resp = await fetch("/api/absen", { method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ image: captureAutoFrame(), tipe: "__preview__",
          location: formatCoordLocation(currentLocation) || null, coords: currentCoords }) });
      if (!resp.ok) return;
      const data = await resp.json();
      if (!data.recognized || autoScanBlocked()) return;
      if (data.quality && !data.quality.ok) return;
      if (data.liveness && data.liveness.ok === false) return;
      beepRecognized();
      await doScan();
    } catch (_) {} finally { _autoBusy = false; }
  }
  updateAutoBtn();
  setInterval(autoScanTick, 1500);

  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) startCamera("user");
  else showFallback(new Error("not supported"));

  /* Filter carousel — visual only, TIDAK mempengaruhi frame yang dikirim ke server
     (captureFrame() pakai ctx.drawImage() dari elemen <video>, yang mengambil pixel
     asli, bukan hasil render CSS filter — jadi recognition tetap pakai foto asli) */
  let currentFilter = "none";
  function setFilter(el) {
    document.querySelectorAll(".filter-item").forEach(e => e.classList.remove("active"));
    el.classList.add("active");
    currentFilter = el.dataset.filter;
    document.getElementById("video").style.filter = currentFilter;
    document.getElementById("result-img").style.filter = currentFilter;
  }

  /* Upload */
  function onUploadChange(input) {
    const file = input.files[0]; if (!file) return;
    const reader = new FileReader();
    reader.onload = e => {
      uploadedDataUrl = e.target.result;
      const prev = document.getElementById("upload-preview");
      prev.src = uploadedDataUrl; prev.style.display = "block";
      document.getElementById("upload-placeholder").style.display = "none";
      document.getElementById("preview-overlay").classList.add("show");
      document.getElementById("btn-change-photo").classList.add("show");
      setStatus("idle","bi-image","Foto siap discan","Tekan tombol Scan di bawah");
    };
    reader.readAsDataURL(file);
  }
  function triggerUpload() { document.getElementById("upload-input").click(); }

  function captureFrame() {
    if (uploadedDataUrl) return uploadedDataUrl;
    const v = document.getElementById("video"), c = document.getElementById("canvas");
    c.width = v.videoWidth || 640; c.height = v.videoHeight || 480;
    const ctx = c.getContext("2d");
    if (currentFacing === "user") { ctx.translate(c.width, 0); ctx.scale(-1, 1); }
    ctx.drawImage(v, 0, 0);
    return c.toDataURL("image/jpeg", 0.9);
  }

  /* Burst kedip untuk liveness: 7 frame @160ms ≈ 1,2 detik (satu siklus kedip).
     ponytail: angka boleh di-tuning lewat env; kalibrasi ulang kalau kamera lambat. */
  const BURST_FRAMES = 7, BURST_GAP_MS = 160, BURST_LEAD_MS = 250;
  function canUseLiveCamera() {
    const v = document.getElementById("video");
    return !uploadedDataUrl && !!stream && !!v.srcObject && v.readyState >= 2;
  }
  function captureBurstFrame() {
    const v = document.getElementById("video"), c = document.createElement("canvas");
    c.width = 360;
    c.height = Math.round(360 * (v.videoHeight || 480) / (v.videoWidth || 640));
    const ctx = c.getContext("2d");
    if (currentFacing === "user") { ctx.translate(c.width, 0); ctx.scale(-1, 1); }
    ctx.drawImage(v, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.7);
  }
  async function captureBurstFrames(n, gapMs) {
    const out = [];
    for (let i = 0; i < n; i++) {
      out.push(captureBurstFrame());
      if (i < n - 1) await new Promise(r => setTimeout(r, gapMs));
    }
    return out;
  }

  /* Tipe toggle */
  function setTipe(t) {
    tipe = t;
    document.getElementById("btn-masuk").className  = "tipe-btn" + (t==="masuk"  ? " active-masuk"  : "");
    document.getElementById("btn-pulang").className = "tipe-btn" + (t==="pulang" ? " active-pulang" : "");
  }

  /* Scan */
  async function doScan() {
    if (locationBlocked) {
      setStatus("error", "bi-geo-alt-fill",
        "Lokasi tidak tersedia",
        "Aktifkan izin lokasi di browser lalu refresh halaman untuk bisa absen."
      );
      return;
    }
    if (document.getElementById("cam-fallback").classList.contains("show") && !uploadedDataUrl) {
      setStatus("error","bi-exclamation-circle","Belum ada foto","Pilih foto terlebih dahulu"); return;
    }
    document.getElementById("btn-scan").disabled = true;
    setStatus("loading",null,"Memproses wajah…","Harap tunggu");
    const b64 = captureFrame();
    const loc = (await Promise.race([
      LOC_READY,
      new Promise(res => setTimeout(res, 4000)).then(() => currentLocation)
    ])) || null;
    const locPayload = formatCoordLocation(loc) || null;
    if (tipe === "masuk") {
      _pendingImage = b64; _pendingLoc = locPayload;
      try {
        const resp = await fetch("/api/absen", { method:"POST", headers:{"Content-Type":"application/json"},
          body: JSON.stringify({image:b64, tipe:"__preview__", location:locPayload, coords:currentCoords, upload:!!uploadedDataUrl}) });
        const data = await resp.json();
        if (data.face_image) { document.getElementById("result-img").src=data.face_image; document.getElementById("result-img").style.display="block"; document.getElementById("video").style.display="none"; }
        if (data.recognized && data.quality && !data.quality.ok) {
          setStatus("error","bi-x-circle","Kualitas foto kurang", data.quality.issues.join("; "));
          document.getElementById("btn-reset").classList.add("show");
          document.getElementById("btn-scan").disabled = false;
        } else if (data.recognized && data.liveness && data.liveness.ok === false) {
          setStatus("error","bi-x-circle","Wajah terlihat statis", data.liveness.reason || "Kemungkinan foto/video statis — gerakkan wajah lalu scan ulang");
          document.getElementById("btn-reset").classList.add("show");
          document.getElementById("btn-scan").disabled = false;
        } else if (data.recognized) {
          document.getElementById("shift-modal-sub").textContent = "Halo " + data.nama + "! Pilih shift untuk absensi masuk hari ini.";
          _selectedShiftId = null; _pendingFaceData = data;
          document.querySelectorAll(".shift-opt").forEach(el => el.classList.remove("active"));
          document.getElementById("btn-confirm-shift").disabled = true;
          document.getElementById("shift-modal").classList.add("show");
        } else {
          setStatus("error","bi-x-circle","Wajah tidak dikenali", data.absen_result?.msg || "Coba lagi");
          document.getElementById("btn-reset").classList.add("show");
          document.getElementById("btn-scan").disabled = false;
        }
      } catch { setStatus("error","bi-wifi-off","Gagal terhubung","Server tidak merespons"); document.getElementById("btn-scan").disabled = false; }
    } else { await submitAbsen(b64, locPayload, null); }
  }

  function selectShift(el) {
    document.querySelectorAll(".shift-opt").forEach(e => e.classList.remove("active"));
    el.classList.add("active"); _selectedShiftId = el.dataset.id;
    document.getElementById("btn-confirm-shift").disabled = false;
  }
  function cancelShift() {
    document.getElementById("shift-modal").classList.remove("show");
    document.getElementById("btn-scan").disabled = false; resetScan();
  }
  async function confirmShift() {
    document.getElementById("shift-modal").classList.remove("show");
    await submitAbsen(uploadedDataUrl || captureFrame(), _pendingLoc, _selectedShiftId);
  }

  async function submitAbsen(b64, locPayload, shiftId) {
    try {
      let frames = null;
      if (canUseLiveCamera()) {
        document.getElementById("result-img").style.display = "none";
        document.getElementById("video").style.display = "block";
        setStatus("loading", null, "Verifikasi liveness", "Kedipkan mata saat ini...");
        await new Promise(r => setTimeout(r, BURST_LEAD_MS));
        frames = await captureBurstFrames(BURST_FRAMES, BURST_GAP_MS);
        b64 = captureFrame();
        setStatus("loading", null, "Memproses wajah.", "Harap tunggu");
      }
      const payload = {image:b64, tipe, location:formatCoordLocation(locPayload), shift_id:shiftId, coords:currentCoords, upload:!!uploadedDataUrl};
      if (frames) payload.frames = frames;
      const resp = await fetch("/api/absen", { method:"POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify(payload) });
      const data = await resp.json();
      if (data.face_image) { document.getElementById("result-img").src=data.face_image; document.getElementById("result-img").style.display="block"; document.getElementById("video").style.display="none"; }
      if (data.recognized) {
        const ar = data.absen_result;
        if (data.liveness && data.liveness.ok === false) {
          setStatus("error","bi-x-circle","Verifikasi liveness gagal", data.liveness.reason || ar.msg);
        } else {
          setStatus(ar.success?"success":"warning", ar.success?"bi-check-circle":"bi-exclamation-triangle", data.nama, ar.msg, "Confidence: "+(data.confidence*100).toFixed(1)+"%", locPayload);
          if (ar.success) { playSuccessSound(); refreshList(); }
        }
      } else { setStatus("error","bi-x-circle","Wajah tidak dikenali", data.absen_result?.msg||"Coba lagi"); }
      document.getElementById("btn-reset").classList.add("show");
    } catch { setStatus("error","bi-wifi-off","Gagal terhubung","Server tidak merespons"); document.getElementById("btn-scan").disabled = false; }
  }

  function resetScan() {
    uploadedDataUrl = null;
    document.getElementById("video").style.display = "block";
    document.getElementById("result-img").style.display = "none";
    document.getElementById("btn-scan").disabled = false;
    document.getElementById("btn-reset").classList.remove("show");
    const prev = document.getElementById("upload-preview"); if(prev){prev.style.display="none";prev.src="";}
    const inp  = document.getElementById("upload-input");   if(inp) inp.value="";
    document.getElementById("upload-placeholder").style.display = "flex";
    document.getElementById("preview-overlay").classList.remove("show");
    document.getElementById("btn-change-photo").classList.remove("show");
    const isFall = document.getElementById("cam-fallback").classList.contains("show");
    setStatus("idle","bi-person-circle","Siap melakukan absensi", isFall?"Pilih foto lalu tekan Scan":"Hadap kamera lalu tekan Scan");
  }

  /* ── setStatus: state "loading" & "idle" tetap tampil di status-box kecil.
     State "success" / "warning" / "error" (termasuk kasus wajah tidak dikenali /
     invalid) sekarang ditampilkan sebagai POPUP di tengah layar, bukan lagi
     numpang di status-box. ── */
  function setStatus(type, iconCls, nama, msg, conf, location) {
    if (type === "loading") {
      const box = document.getElementById("status-box");
      box.className = "";
      box.innerHTML = `<div class="spinner"></div><div><div class="status-nama">${escHtml(nama)}</div><div class="status-msg">${escHtml(msg)}</div></div>`;
      return;
    }
    if (type === "idle") {
      const box = document.getElementById("status-box");
      box.className = "";
      box.innerHTML = `<span class="status-icon"><i class="bi ${iconCls}" style="font-size:28px;color:var(--muted);"></i></span>
        <div><div class="status-nama">${escHtml(nama)}</div><div class="status-msg">${escHtml(msg)}</div></div>`;
      return;
    }
    // success / warning / error -> popup, status-box kembali ke kondisi netral
    const box = document.getElementById("status-box");
    box.className = "";
    box.innerHTML = `<span class="status-icon"><i class="bi bi-person-circle" style="font-size:28px;color:var(--muted);"></i></span>
      <div><div class="status-nama">Siap melakukan absensi</div><div class="status-msg">Hadap kamera lalu tekan Scan</div></div>`;
    showPopup(type, iconCls, nama, msg, conf, location);
  }

  /* ── Popup engine ── */
  let _popupTimer = null;
  const POPUP_DURATION = { success: 3000, warning: 5000, error: 6000 };

  function showPopup(type, iconCls, title, msg, extra, location) {
    clearTimeout(_popupTimer);
    const backdrop = document.getElementById("absen-popup-backdrop");
    const card     = document.getElementById("absen-popup");
    card.className = "absen-popup " + type;

    document.getElementById("popup-icon").innerHTML = `<i class="bi ${iconCls || (type==='success'?'bi-check-circle':type==='warning'?'bi-exclamation-triangle':'bi-x-circle')}"></i>`;
    document.getElementById("popup-title").textContent = title || "";
    document.getElementById("popup-msg").textContent = msg || "";
    document.getElementById("popup-extra").innerHTML = extra ? escHtml(extra) : "";
    document.getElementById("popup-loc").innerHTML = location
      ? `<i class="bi bi-geo-alt" style="font-size:11px;margin-top:2px;"></i><span>${escHtml(location)}</span>`
      : "";

    backdrop.classList.add("show");

    const fill = document.getElementById("popup-bar-fill");
    const duration = POPUP_DURATION[type] || 4000;
    fill.style.transition = "none";
    fill.style.transform = "scaleX(1)";
    // force reflow supaya transisi berikutnya jalan dari 1 -> 0
    void fill.offsetWidth;
    fill.style.transition = `transform ${duration}ms linear`;
    fill.style.transform = "scaleX(0)";

    _popupTimer = setTimeout(closePopup, duration);
  }

  function closePopup() {
    clearTimeout(_popupTimer);
    document.getElementById("absen-popup-backdrop").classList.remove("show");
  }

  function escHtml(s) {
    if (!s) return "";
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }

  async function refreshList() {
    const resp = await fetch("/api/absensi-hari-ini");
    const data = await resp.json();
    document.getElementById("n-masuk").textContent  = data.filter(d=>d.tipe==="masuk").length;
    document.getElementById("n-pulang").textContent = data.filter(d=>d.tipe==="pulang").length;
    document.getElementById("absen-list").innerHTML = [...data].reverse().map(d =>
      `<div class="absen-item">
        <span class="status-badge ${d.tipe==='masuk'?'badge-masuk':'badge-pulang'}">${d.tipe.toUpperCase()}</span>
        <span class="absen-nama">${escHtml(d.nama)}</span>
        <span class="absen-waktu">${d.waktu.slice(11,16)}</span>
      </div>`
    ).join("") || `<div style="text-align:center;color:var(--muted);padding:32px 0;font-size:.84rem;">Belum ada absensi hari ini</div>`;
  }
  setInterval(refreshList, 15000);
