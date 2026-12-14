function openEditGaji(kid, gaji) {
  document.getElementById('eg-kid').value = kid;
  const display = document.getElementById('eg-gaji');
  display.value = formatRupiah(gaji);
  display.nextElementSibling.value = gaji;
  new bootstrap.Modal(document.getElementById('modalEditGaji')).show();
}
