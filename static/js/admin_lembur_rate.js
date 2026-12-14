function openEditRate(divisiId, rate, ket) {
  document.getElementById('er-divisi').value = divisiId;
  const display = document.getElementById('er-rate');
  display.value = formatRupiah(rate);
  display.nextElementSibling.value = rate;
  document.getElementById('er-ket').value = ket;
  new bootstrap.Modal(document.getElementById('modalEditRate')).show();
}
