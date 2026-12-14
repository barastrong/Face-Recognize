  function openReview(id, nama, tanggal, jam) {
    document.getElementById('modal-info').textContent = nama + ' · ' + tanggal + ' · ' + jam;
    document.getElementById('modal-form').action = '/admin/overtime/' + id + '/update';
    var modal = new bootstrap.Modal(document.getElementById('modalReview'));
    modal.show();
  }
