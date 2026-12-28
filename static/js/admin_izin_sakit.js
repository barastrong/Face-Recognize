  function openTambah() {
    new bootstrap.Modal(document.getElementById('modalTambah')).show();
  }
  function openEdit(id, tanggal, jenis, keterangan) {
    document.getElementById('form-edit').action = '/admin/izin-sakit/edit/' + id;
    document.getElementById('edit-tanggal').value = tanggal;
    document.getElementById('edit-jenis').value = (jenis || 'izin').toLowerCase();
    document.getElementById('edit-keterangan').value = keterangan;
    new bootstrap.Modal(document.getElementById('modalEdit')).show();
  }
  function openReview(id, nama, tanggal, jenis, status, catatan) {
    document.getElementById('review-info').textContent = nama + ' · ' + tanggal + ' · ' + (jenis || 'izin').toLowerCase();
    document.getElementById('modal-form-review').action = '/admin/izin-sakit/' + id + '/putuskan';
    document.getElementById('review-status').value = status || 'pending';
    document.getElementById('review-catatan').value = catatan || '';
    new bootstrap.Modal(document.getElementById('modalReview')).show();
  }
