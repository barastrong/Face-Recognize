function showModal(id) { document.getElementById(id).classList.add('show'); }
function hideModal(id) { document.getElementById(id).classList.remove('show'); }

document.querySelectorAll('.shift-modal-backdrop').forEach(function(el) {
  el.addEventListener('click', function(e) {
    if (e.target === el) el.classList.remove('show');
  });
});

function openEditPola(grupId, nama) {
  document.getElementById('polaGrupNama').textContent = nama;
  document.querySelectorAll('[id^="formPola"]').forEach(function(f) { f.style.display = 'none'; });
  var form = document.getElementById('formPola' + grupId);
  if (form) form.style.display = 'block';
  showModal('modalEditPola');
}

function openAnggota(grupId, nama) {
  document.querySelectorAll('[id^="tabelAnggota"]').forEach(function(el) { el.style.display = 'none'; });
  var el = document.getElementById('tabelAnggota' + grupId);
  if (el) {
    el.style.display = 'block';
    el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

/* ── Multiselect per grup ── */
function toggleMsG(gid) {
  var dd = document.getElementById('msDropG' + gid);
  var ch = document.getElementById('msChevronG' + gid);
  var open = dd.style.display === 'block';
  dd.style.display = open ? 'none' : 'block';
  ch.style.transform = open ? '' : 'rotate(180deg)';
}

document.addEventListener('click', function(e) {
  document.querySelectorAll('[id^="msWrapG"]').forEach(function(wrap) {
    if (!wrap.contains(e.target)) {
      var gid = wrap.id.replace('msWrapG', '');
      var dd = document.getElementById('msDropG' + gid);
      if (dd) dd.style.display = 'none';
      var ch = document.getElementById('msChevronG' + gid);
      if (ch) ch.style.transform = '';
    }
  });
});

function updateMsG(gid) {
  var checked = [...document.querySelectorAll('.ms-cb-g' + gid + ':checked')];
  var total   = document.querySelectorAll('.ms-cb-g' + gid).length;
  var label   = document.getElementById('msLabelG' + gid);
  var allCb   = document.getElementById('msAllG' + gid);

  label.style.color = checked.length ? '#212529' : '#6c757d';
  label.textContent = checked.length === 0
    ? '\u2014 Tambah Karyawan ke Grup \u2014'
    : checked.length === 1
      ? checked[0].dataset.label
      : checked.length + ' karyawan dipilih';

  allCb.checked       = checked.length === total;
  allCb.indeterminate = checked.length > 0 && checked.length < total;

  document.getElementById('msHiddenG' + gid).innerHTML =
    checked.map(function(cb) {
      return '<input type="hidden" name="karyawan_id" value="' + cb.value + '">';
    }).join('');
}

function toggleAllG(gid, cb) {
  document.querySelectorAll('.ms-item-g' + gid).forEach(function(el) {
    if (el.style.display !== 'none') {
      el.querySelector('input[type=checkbox]').checked = cb.checked;
    }
  });
  updateMsG(gid);
}

function filterMsG(gid, q) {
  q = q.toLowerCase();
  document.querySelectorAll('.ms-item-g' + gid).forEach(function(el) {
    el.style.display = el.textContent.toLowerCase().includes(q) ? '' : 'none';
  });
}

/* Hover effect */
document.querySelectorAll('[class^="ms-item-g"]').forEach(function(el) {
  el.addEventListener('mouseover', function() { el.style.background = '#f0f4ff'; });
  el.addEventListener('mouseout',  function() { el.style.background = '#fff'; });
});

/* Validasi submit */
document.querySelectorAll('[id^="formAnggota"]').forEach(function(form) {
  form.addEventListener('submit', function(e) {
    var gid = form.id.replace('formAnggota', '');
    if (!document.querySelector('.ms-cb-g' + gid + ':checked')) {
      e.preventDefault();
      alert('Pilih minimal 1 karyawan.');
    }
  });
});
