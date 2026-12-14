  var shiftPulang = window.SHIFT_PULANG || '';
  function pad(n) { return String(n).padStart(2,'0'); }
  function toMinutes(t) { var p = t.split(':'); return parseInt(p[0],10)*60 + parseInt(p[1],10); }

  var mulaiEl   = document.getElementById('mulai');
  var selesaiEl = document.getElementById('selesai');

  // Default jam: mulai dari jam pulang shift, selesai 1 jam setelahnya
  var defMulaiH = shiftPulang ? parseInt(shiftPulang.split(':')[0], 10) : 17;
  if (isNaN(defMulaiH)) defMulaiH = 17;
  mulaiEl.value = pad(defMulaiH) + ':00';
  var defSelesaiH = (defMulaiH + 1) % 24;
  selesaiEl.value = pad(defSelesaiH) + ':00';

  function updatePreview() {
    var m = mulaiEl.value, s = selesaiEl.value;
    if (!m || !s) {
      document.getElementById('prev-mulai').textContent   = '--:--';
      document.getElementById('prev-selesai').textContent = '--:--';
      document.getElementById('prev-dur').textContent     = '—';
      return;
    }
    document.getElementById('prev-mulai').textContent   = m;
    document.getElementById('prev-selesai').textContent = s;
    var diff = toMinutes(s) - toMinutes(m);
    if (diff < 0) diff += 1440;
    var dh = Math.floor(diff/60), dm = diff%60;
    document.getElementById('prev-dur').textContent = diff === 0 ? '—' : (dh?dh+'j ':'')+(dm?dm+'m':'');
  }
  mulaiEl.addEventListener('input', updatePreview);
  selesaiEl.addEventListener('input', updatePreview);
  updatePreview();

  document.getElementById('ot-form').addEventListener('submit', function(e){
    if (!mulaiEl.value || !selesaiEl.value) {
      e.preventDefault();
      alert('Lengkapi jam mulai dan selesai.');
      return;
    }
    if (mulaiEl.value === selesaiEl.value) {
      e.preventDefault();
      alert('Jam mulai dan selesai tidak boleh sama.');
    }
  });

  function toggleForm() {
    var panel = document.getElementById('form-panel');
    var btn   = document.getElementById('btn-toggle');
    var isOpen = panel.classList.contains('open');
    if (isOpen) {
      panel.classList.remove('open');
      btn.innerHTML = '<i class="bi bi-plus-lg"></i> Ajukan Lembur';
    } else {
      panel.classList.add('open');
      btn.innerHTML = '<i class="bi bi-x-lg"></i> Tutup';
    }
  }

  // Hitung durasi di tabel riwayat
  document.querySelectorAll('td[data-mulai]').forEach(function(td){
    var m = td.dataset.mulai.split(':'), s = td.dataset.selesai.split(':');
    var diff = (parseInt(s[0],10)*60+parseInt(s[1],10)) - (parseInt(m[0],10)*60+parseInt(m[1],10));
    if (diff < 0) diff += 1440;
    var dh = Math.floor(diff/60), dm = diff%60;
    td.textContent = ((dh?dh+'j ':'')+(dm?dm+'m':'')) || '—';
  });
