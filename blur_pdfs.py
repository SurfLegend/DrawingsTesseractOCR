#!/usr/bin/env python3
"""
blur_pdfs.py v3 — heavily blur all text in drawing scans EXCEPT the two zones
the OCR pipeline needs (zone1 = обозначение 120x15 мм, zone2 = наименование
70x25 мм), detected with the same geometry code as recognition/recognize.py.

v3 changes (fix recognition regressions of v2):
  * LOSSLESS PDF output (DeviceGray/DeviceRGB + FlateDecode, hand-built
    writer). v2 used PIL's JPEG-encoded PDF; the JPEG round-trip degraded
    zone text below tesseract's confidence threshold (designation tokens
    like ВШЛК.dddddd.ddd read at conf 0 instead of 12-93 on clean scans).
  * MediaBox written one ULP below W*72/dpi so pypdfium2's ceil()-based
    re-render is EXACTLY the original pixel size — zone pixels survive the
    PDF round-trip bit-identically (v2 gained +1px per axis + resampling).
    Every output is re-rendered and pixel-diffed against the saved array.
  * Sheet frame (largest Otsu contour, dilated band) kept sharp: v2's blur
    smudges hijacked preprocess_image's deskew/document-crop on dense
    sheets (415433: spurious 0.69 deg deskew + 3135x1449 crop -> title
    block cropped away, zones lost).

Blur = pixelation (block PIX_BLOCK px @ dpi) + gaussian sigma BLUR_SIGMA,
applied only to ink components that are not long straight lines (drawing
geometry is preserved). Output: one-page raster PDF per input, --dpi.

Usage:
  python blur_pdfs.py --input DIR --output DIR [--dpi 300] [--preview DIR]
"""
import argparse
import math
import os
import sys
import time
import zlib

import numpy as np
import cv2
from PIL import Image
import pypdfium2 as pdfium

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'recognition'))
import recognize  # reuse detect_zones_by_geometry

Image.MAX_IMAGE_PIXELS = None

PIX_BLOCK = 10      # pixelation block size (px @ render dpi)
BLUR_SIGMA = 8.0    # gaussian sigma after pixelation
DILATE_PX = 9       # halo coverage around ink components
FRAME_THICK = 15    # sheet-frame band kept sharp (px)


def render_pdf(pdf_path, dpi):
    with open(pdf_path, 'rb') as f:
        content = f.read()
    pdf = pdfium.PdfDocument(content)
    page = pdf[0]
    bitmap = page.render(scale=dpi / 72.0)
    pil_img = bitmap.to_pil().convert('RGB')
    page.close()
    pdf.close()
    return pil_img


def get_page_size(pdf_path):
    """Page size as pdfium itself parses it (MediaBox numbers are quantized
    to float32 internally!). Reusing these values as our MediaBox guarantees
    the re-render canvas matches the original's exactly."""
    with open(pdf_path, 'rb') as f:
        content = f.read()
    pdf = pdfium.PdfDocument(content)
    page = pdf[0]
    size = (page.get_width(), page.get_height())
    page.close()
    pdf.close()
    return size


def deskew_params(image_pil):
    """Replica of recognize.preprocess_image deskew; returns
    (angle, x0, y0, x1, y1) — EFFECTIVE (clipped) crop rect in ORIGINAL
    frame coords, i.e. pre frame == rotated_img[y0:y1, x0:x1]."""
    img = np.array(image_pil)
    oh, ow = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0, 0, ow, oh
    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    angle = rect[-1]
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90
    if abs(angle) > 0.5:
        M = cv2.getRotationMatrix2D((ow // 2, oh // 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (ow, oh), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    margin = 10
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(ow, x + w + margin), min(oh, y + h + margin)
    return angle, x0, y0, x1, y1


def build_text_mask(gray):
    """Ink mask minus long straight lines (drawing geometry)."""
    h, w = gray.shape
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(50, w // 20), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(50, h // 20)))
    long_h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk)
    long_v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)
    lines = cv2.dilate(cv2.bitwise_or(long_h, long_v),
                       cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    text_like = cv2.bitwise_and(ink, cv2.bitwise_not(lines))
    text_like = cv2.dilate(text_like, cv2.getStructuringElement(
        cv2.MORPH_RECT, (DILATE_PX * 2 + 1, DILATE_PX * 2 + 1)))
    return text_like


def heavy_blur(img, mask):
    """Pixelate + gaussian blur, applied only where mask > 0."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // PIX_BLOCK), max(1, h // PIX_BLOCK)),
                       interpolation=cv2.INTER_AREA)
    pix = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    blurred = cv2.GaussianBlur(pix, (0, 0), BLUR_SIGMA)
    m3 = (mask > 0)[:, :, None]
    return np.where(m3, blurred, img).astype(np.uint8)


def write_lossless_pdf(img, out_path, dpi, mb_w, mb_h):
    """Hand-built lossless PDF (FlateDecode), no external deps.

    MediaBox reuses the ORIGINAL page's pdfium-parsed size (mb_w/mb_h from
    get_page_size), so ceil(MediaBox * dpi/72) equals the original canvas
    exactly and the re-render is 1:1 — zone pixels survive bit-identically.
    (PDFium parses MediaBox numbers as float32; do NOT nudge them in double
    space — that was v3's first bug.)
    img: HxWx3 uint8; embedded as DeviceGray when channels are identical,
    DeviceRGB otherwise.
    """
    H, W = img.shape[:2]
    scale = dpi / 72.0
    pure_gray = bool((img[:, :, 0] == img[:, :, 1]).all()
                     and (img[:, :, 1] == img[:, :, 2]).all())

    # sanity: the canvas this MediaBox yields must equal our pixel size
    cw = math.ceil(float(np.float32(mb_w)) * scale)
    ch = math.ceil(float(np.float32(mb_h)) * scale)
    if (cw, ch) != (W, H):
        raise RuntimeError(
            f'MediaBox {mb_w!r}x{mb_h!r} -> canvas {(cw, ch)} != image {(W, H)}')

    # Draw the image at EXACTLY the MediaBox size (mb_w x mb_h), NOT at
    # W*72/dpi x H*72/dpi. The latter overflows the float32-parsed MediaBox by
    # up to ~0.16pt vertically (H*72/dpi rounds up the pixel count), forcing
    # pdfium to resample -> +-1..3 noise across the sheet that drops borderline
    # low-conf designation tokens to conf 0. Drawing at mb_w/mb_h makes the
    # re-render bit-identical to the embedded array (verified max=0).
    w_pt, h_pt = mb_w, mb_h

    if pure_gray:
        cs, planes = '/DeviceGray', 1
        data = img[:, :, 0]
    else:
        cs, planes = '/DeviceRGB', 3
        data = img
    # NOTE: pdfium renders FlateDecode image samples TOP-DOWN (first stored
    # row = top row) — do NOT flip (verified empirically; the v3 first attempt
    # flipped bottom-up and rendered the sheet upside down).
    comp = zlib.compress(data.tobytes(), 6)
    content = f'q {w_pt!r} 0 0 {h_pt!r} 0 0 cm /Im0 Do Q\n'.encode('ascii')

    objs = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        (f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {mb_w!r} {mb_h!r}] '
         f'/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>').encode('ascii'),
        (f'<< /Type /XObject /Subtype /Image /Width {W} /Height {H} '
         f'/ColorSpace {cs} /BitsPerComponent 8 /Filter /FlateDecode '
         f'/Length {len(comp)} >>').encode('ascii'),
        f'<< /Length {len(content)} >>'.encode('ascii'),
    ]

    out = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
    offsets = []

    def emit(i, body, stream=None):
        offsets.append(len(out))
        out.extend(f'{i} 0 obj\n'.encode('ascii') + body + b'\n')
        if stream is not None:
            out.extend(b'stream\n' + stream + b'\nendstream\n')
        out.extend(b'endobj\n')

    for i, body in enumerate(objs, 1):
        emit(i, body, comp if i == 4 else (content if i == 5 else None))

    xref_off = len(out)
    out += b'xref\n0 6\n0000000000 65535 f \n'
    for off in offsets:
        out += f'{off:010d} 00000 n \n'.encode('ascii')
    out += (f'trailer\n<< /Size 6 /Root 1 0 R >>\n'
            f'startxref\n{xref_off}\n%%EOF\n').encode('ascii')

    with open(out_path, 'wb') as f:
        f.write(out)
    return pure_gray


def process(pdf_path, out_path, dpi, preview_dir=None, base_name=None):
    base = base_name or os.path.splitext(os.path.basename(pdf_path))[0]
    mb_w, mb_h = get_page_size(pdf_path)   # pdfium-parsed original page size
    orig = np.array(render_pdf(pdf_path, dpi))
    oh, ow = orig.shape[:2]

    # preprocess exactly like the pipeline, capturing the frame parameters
    pre_pil = recognize.preprocess_image(Image.fromarray(orig))
    angle, x0, y0, x1, y1 = deskew_params(Image.fromarray(orig))
    pre = np.array(pre_pil)
    assert pre.shape[:2] == (y1 - y0, x1 - x0), \
        f'frame mismatch: pre={pre.shape[:2]} vs crop={(y1-y0, x1-x0)}'

    # zones detected by the pipeline's own geometry code (in PRE frame)
    scratch = '/tmp/blur_scratch'
    os.makedirs(scratch, exist_ok=True)
    z1, z2 = recognize.detect_zones_by_geometry(
        pre_pil,
        os.path.join(scratch, base + '_geom.log'),
        os.path.join(scratch, base + '_zones.jpg'))

    # text mask in PRE frame, zones kept sharp
    gray_pre = cv2.cvtColor(pre, cv2.COLOR_RGB2GRAY)
    mask_pre = build_text_mask(gray_pre)

    # v3: keep the sheet frame sharp (largest Otsu contour band) so the
    # pipeline's deskew + document crop stay stable on the blurred scan
    _, ink_clean = cv2.threshold(gray_pre, 0, 255,
                                 cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(ink_clean, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        band = np.zeros_like(mask_pre)
        cv2.drawContours(band, [largest], -1, 255, FRAME_THICK)
        mask_pre = cv2.bitwise_and(mask_pre, cv2.bitwise_not(band))

    zones_found = []
    for name, box in (('zone1', z1), ('zone2', z2)):
        if box:
            x, y, w, h = box
            mask_pre[y:y + h, x:x + w] = 0
            zones_found.append(name)

    # map mask back to ORIGINAL frame: place into full rotated canvas, un-rotate
    mask_rot = np.zeros((oh, ow), np.uint8)
    mask_rot[y0:y1, x0:x1] = mask_pre
    if abs(angle) > 0.5:
        M_inv = cv2.getRotationMatrix2D((ow // 2, oh // 2), -angle, 1.0)
        mask_rot = cv2.warpAffine(mask_rot, M_inv, (ow, oh),
                                  flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    result = heavy_blur(orig, mask_rot)
    pure_gray = write_lossless_pdf(result, out_path, dpi, mb_w, mb_h)

    # round-trip check: re-render must match the saved array (1:1, lossless)
    chk = np.array(render_pdf(out_path, dpi))
    if chk.shape != result.shape:
        raise RuntimeError(f'roundtrip size mismatch: {chk.shape} vs {result.shape}')
    dmax = int(np.abs(chk.astype(np.int16) - result.astype(np.int16)).max())
    rt = f'lossless(gray={pure_gray}) roundtrip maxdiff={dmax}'

    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)
        # full-page preview of the saved (blurred) drawing
        prev = result.copy()
        ph, pw = prev.shape[:2]
        scale = min(1.0, 1600.0 / max(ph, pw))
        if scale < 1.0:
            prev = cv2.resize(prev, (int(pw * scale), int(ph * scale)),
                              interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(preview_dir, base + '_full.jpg'),
                    cv2.cvtColor(prev, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        # stamp tightness check: sharp (pre frame) vs blurred (original frame),
        # zone boxes mapped pre -> orig so both crops show the same stamp area
        boxes = [b for b in (z1, z2) if b]
        if boxes:
            cxc, cyc = ow // 2, oh // 2
            if abs(angle) > 0.5:
                M_inv = cv2.getRotationMatrix2D((cxc, cyc), -angle, 1.0)
            else:
                M_inv = np.array([[1, 0, x0 - cxc], [0, 1, y0 - cyc]], np.float64)
                M_inv = np.vstack([M_inv, [0, 0, 1]])[:2]

            def to_orig(pt):
                q = np.array([pt[0] + x0, pt[1] + y0, 1.0])
                r = M_inv @ q
                return r[0] + cxc - x0 if abs(angle) <= 0.5 else r[0], \
                       r[1] + cyc - y0 if abs(angle) <= 0.5 else r[1]

            pts = []
            for bx, by, bw, bh in boxes:
                for px, py in ((bx, by), (bx + bw, by), (bx, by + bh), (bx + bw, by + bh)):
                    pts.append(to_orig((px, py)))
            bx0 = int(min(p[0] for p in pts)) - 250
            by0 = int(min(p[1] for p in pts)) - 250
            bx1 = int(max(p[0] for p in pts)) + 250
            by1 = int(max(p[1] for p in pts)) + 250
            bx0, by0 = max(0, bx0), max(0, by0)
            bx1, by1 = min(ow, bx1), min(oh, by1)
            sharp_c = orig[by0:by1, bx0:bx1]
            blur_c = result[by0:by1, bx0:bx1]
            hmin = min(sharp_c.shape[0], blur_c.shape[0])
            wmin = min(sharp_c.shape[1], blur_c.shape[1])
            sharp_c = sharp_c[:hmin, :wmin]
            blur_c = blur_c[:hmin, :wmin]
            sep = np.full((hmin, 20, 3), 128, np.uint8)
            combo = np.hstack([sharp_c, sep, blur_c])
            cv2.imwrite(os.path.join(preview_dir, base + '_stamp_compare.jpg'),
                        cv2.cvtColor(combo, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])

    return zones_found, rt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--dpi', type=int, default=300)
    ap.add_argument('--preview', default=None)
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    files = sorted(f for f in os.listdir(args.input) if f.lower().endswith('.pdf'))
    print(f'{len(files)} PDFs to blur', flush=True)

    recognize.CONFIG['DPI'] = args.dpi
    t0 = time.time()
    for f in files:
        src = os.path.join(args.input, f)
        dst = os.path.join(args.output, f)
        zones, rt = process(src, dst, args.dpi, args.preview)
        print(f'[OK] {f}  zones={zones or "NONE"}  {rt}  ({time.time()-t0:.0f}s)', flush=True)
    print(f'Done in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()