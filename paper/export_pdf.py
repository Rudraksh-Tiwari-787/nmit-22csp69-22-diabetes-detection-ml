"""Word COM helpers: resave (strict -> transitional docx) and export PDF + page PNGs."""
import sys, os
import win32com.client as win32


def _word():
    w = win32.DispatchEx('Word.Application')
    w.Visible = False
    w.DisplayAlerts = 0
    return w


def resave(src, dst):
    w = _word()
    try:
        d = w.Documents.Open(os.path.abspath(src), ReadOnly=True, AddToRecentFiles=False)
        d.SaveAs2(os.path.abspath(dst), FileFormat=12)  # wdFormatXMLDocument (transitional)
        d.Close(False)
    finally:
        w.Quit()


def to_pdf(src, pdf, pngdir=None, dpi=80):
    w = _word()
    try:
        d = w.Documents.Open(os.path.abspath(src), ReadOnly=True, AddToRecentFiles=False)
        d.ExportAsFixedFormat(os.path.abspath(pdf), 17)  # wdExportFormatPDF
        pages = d.ComputeStatistics(2)
        d.Close(False)
    finally:
        w.Quit()
    print('pages', pages)
    if pngdir:
        import pymupdf
        os.makedirs(pngdir, exist_ok=True)
        doc = pymupdf.open(pdf)
        for i, pg in enumerate(doc, 1):
            pg.get_pixmap(dpi=dpi).save(os.path.join(pngdir, 'page-%02d.png' % i))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'resave':
        resave(sys.argv[2], sys.argv[3])
    elif cmd == 'pdf':
        to_pdf(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None,
               int(sys.argv[5]) if len(sys.argv) > 5 else 80)
