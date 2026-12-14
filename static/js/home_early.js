  var shiftPulang = window.SHIFT_PULANG || '';
  function pad(n) { return String(n).padStart(2,'0'); }
  function toMinutes(t) { var p = t.split(':'); return parseInt(p[0],10)*60 + parseInt(p[1],10); }

  var normalEl = document.getElementById('normal');
  var awalEl   = document.getElementById('awal');

  // Default jam: normal dari jam pulang shift, awal 1 jam sebelumnya
  var defNormalH = shiftPulang ? parseInt(shiftPulang.split(':')[0], 10) : 17;
  if (isNaN(defNormalH)) defNormalH = 17;
  normalEl.value = pad(defNormalH) + ':00';
  var defAwalH = defNormalH - 1 >= 0 ? defNormalH - 1 : 0;
  awalEl.value = pad(defAwalH) + ':00';

  function updatePreview() {
    var n = normalEl.value, a = awalEl.value;
    var badge  = document.getElementById('diff-badge');
    var diffEl = document.getElementById('prev-diff');

    if (!n || !a) {
      document.getElementById('prev-normal').textContent = '--:--';
      document.getElementById('prev-awal').textContent   = '--:--';
      diffEl.textContent = '—';
      return;
    }
    document.getElementById('prev-normal').textContent = n;
    document.getElementById('prev-awal').textContent   = a;

    var diff = toMinutes(n) - toMinutes(a);
    if (diff > 0) {
      var dh = Math.floor(diff/60), dm = diff%60;
      diffEl.textContent = (dh?dh+'j ':'')+(dm?dm+'m':'');
      badge.style.background = 'rgba(245,158,11,.1)'; badge.style.border = '1px solid rgba(245,158,11,.25)';
      diffEl.style.color = 'var(--amber)';
    } else if (diff === 0) {
      diffEl.textContent = '—';
      badge.style.background = 'rgba(255,255,255,.025)'; badge.style.border = '1px solid var(--border)';
      diffEl.style.color = 'var(--text)';
    } else {
      diffEl.textContent = 'Lebih lambat!';
      badge.style.background = 'rgba(239,68,68,.1)'; badge.style.border = '1px solid rgba(239,68,68,.25)';
      diffEl.style.color = 'var(--red)';
    }
  }
  normalEl.addEventListener('input', updatePreview);
  awalEl.addEventListener('input', updatePreview);
  updatePreview();

  document.getElementById('he-form').addEventListener('submit', function(e){
    if (!normalEl.value || !awalEl.value) {
      e.preventDefault();
      alert('Lengkapi jam normal dan jam pulang awal.');
      return;
    }
    if (toMinutes(awalEl.value) >= toMinutes(normalEl.value)) {
      e.preventDefault();
      alert('Jam pulang awal harus lebih awal dari jam pulang normal.');
    }
  });

  function toggleForm() {
    var panel = document.getElementById('form-panel');
    var btn   = document.getElementById('btn-toggle');
    var isOpen = panel.classList.contains('open');
    if (isOpen) {
      panel.classList.remove('open');
      btn.innerHTML = '<i class="bi bi-plus-lg"></i> Ajukan Pulang Awal';
    } else {
      panel.classList.add('open');
      btn.innerHTML = '<i class="bi bi-x-lg"></i> Tutup';
    }
  }
