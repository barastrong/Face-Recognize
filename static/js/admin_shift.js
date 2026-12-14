  function openEditShift(btn) {
    document.getElementById('formEditShift').action = '/admin/shift/edit/' + btn.dataset.id;
    document.getElementById('editNama').value = btn.dataset.nama;
    document.getElementById('editMasuk').value = btn.dataset.masuk;
    document.getElementById('editPulang').value = btn.dataset.pulang;
    document.getElementById('editToleransi').value = btn.dataset.toleransi;
    document.getElementById('editMalam').value = btn.dataset.malam;
    document.getElementById('editKet').value = btn.dataset.ket;
    var modal = new bootstrap.Modal(document.getElementById('modalEditShift'));
    modal.show();
  }
