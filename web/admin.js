// Legacy /admin/app.js ES-module compatibility shim.
// Production Admin UI sources are modularized under:
//   web/admin.html, web/admin/partials/*.html, web/admin/css/*.css, web/admin/js/**/*.js
// Entry point loaded by web/admin.html: <script type="module" src="/admin/assets/js/core/boot.js"></script>.
import '/admin/assets/js/core/boot.js';
