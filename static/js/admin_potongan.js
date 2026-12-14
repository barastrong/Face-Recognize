function openEditPotongan(jenis, nominal, ket) {
  document.getElementById('ep-jenis').value = jenis;
  const display = document.getElementById('ep-nominal');
  display.value = formatRupiah(nominal);
  display.nextElementSibling.value = nominal;
  document.getElementById('ep-ket').value = ket;
  new bootstrap.Modal(document.getElementById('modalEditPotongan')).show();
}
function syncJenis(val) {
  // auto-fill keterangan hint
}
