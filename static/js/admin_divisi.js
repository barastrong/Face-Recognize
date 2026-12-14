function openEdit(id, nama, ket) {
  document.getElementById('edit-nama').value = nama;
  document.getElementById('edit-ket').value = ket;
  document.getElementById('edit-form').action = '/admin/divisi/edit/' + id;
  new bootstrap.Modal(document.getElementById('modalEdit')).show();
}
