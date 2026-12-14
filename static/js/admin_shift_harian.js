function toggleMs() {
  const dd = document.getElementById('msDropdown');
  const ch = document.getElementById('msChevron');
  const open = dd.style.display === 'block';
  dd.style.display = open ? 'none' : 'block';
  ch.style.transform = open ? '' : 'rotate(180deg)';
  if (!open) document.getElementById('msSearch').focus();
}

document.addEventListener('click', function(e) {
  if (!document.getElementById('msWrap').contains(e.target))
    document.getElementById('msDropdown').style.display = 'none';
});

function updateMs() {
  const checked = [...document.querySelectorAll('.ms-cb:checked')];
  const total   = document.querySelectorAll('.ms-cb').length;
  const label   = document.getElementById('msLabel');
  const allCb   = document.getElementById('msAll');

  label.style.color = checked.length ? 'var(--text)' : 'var(--text-muted)';
  label.textContent = checked.length === 0
    ? '\u2014 Pilih Karyawan \u2014'
    : checked.length === 1
      ? checked[0].dataset.label
      : checked.length + ' karyawan dipilih';

  allCb.checked       = checked.length === total;
  allCb.indeterminate = checked.length > 0 && checked.length < total;

  document.getElementById('msHidden').innerHTML =
    checked.map(cb => `<input type="hidden" name="karyawan_id" value="${cb.value}">`).join('');
}

function toggleAll(cb) {
  document.querySelectorAll('.ms-cb').forEach(el => {
    if (el.closest('.ms-item').style.display !== 'none') el.checked = cb.checked;
  });
  updateMs();
}

function filterMs(q) {
  q = q.toLowerCase();
  document.querySelectorAll('.ms-item').forEach(el => {
    el.style.display = el.textContent.toLowerCase().includes(q) ? '' : 'none';
  });
}

document.querySelector('form[action*="simpan"]').addEventListener('submit', function(e) {
  if (!document.querySelector('.ms-cb:checked')) {
    e.preventDefault();
    alert('Pilih minimal 1 karyawan.');
  }
});
