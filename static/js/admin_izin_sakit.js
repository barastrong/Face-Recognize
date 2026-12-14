  function openTambah() {
    new bootstrap.Modal(document.getElementById('modalTambah')).show();
  }
  function openEdit(id, tanggal, jenis, keterangan) {
    document.getElementById('form-edit').action = '/admin/izin-sakit/edit/' + id;
    document.getElementById('edit-tanggal').value = tanggal;
    document.getElementById('edit-jenis').value = jenis;
    document.getElementById('edit-keterangan').value = keterangan;
    new bootstrap.Modal(document.getElementById('modalEdit')).show();
  }
