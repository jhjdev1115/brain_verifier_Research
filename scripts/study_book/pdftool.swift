// swift pdftool.swift outline in.pdf            -> "depth<TAB>page<TAB>title" per bookmark
// swift pdftool.swift render in.pdf outdir scale -> outdir/p001.png ...
import AppKit
import PDFKit
let a = CommandLine.arguments
guard let doc = PDFDocument(url: URL(fileURLWithPath: a[2])) else { fatalError("cannot open") }
if a[1] == "outline" {
    func walk(_ o: PDFOutline, _ d: Int) {
        for i in 0..<o.numberOfChildren {
            let c = o.child(at: i)!
            if let p = c.destination?.page { print("\(d)\t\(doc.index(for: p) + 1)\t\(c.label ?? "")") }
            walk(c, d + 1)
        }
    }
    if let r = doc.outlineRoot { walk(r, 0) }
    print("pages\t\(doc.pageCount)")
} else {
    let s = CGFloat(Double(a[4])!)
    for i in 0..<doc.pageCount {
        let p = doc.page(at: i)!, b = p.bounds(for: .mediaBox)
        let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(b.width * s), pixelsHigh: Int(b.height * s), bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        let g = NSGraphicsContext(bitmapImageRep: rep)!.cgContext
        g.setFillColor(NSColor.white.cgColor); g.fill(CGRect(x: 0, y: 0, width: b.width * s, height: b.height * s)); g.scaleBy(x: s, y: s)
        p.draw(with: .mediaBox, to: g)
        try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: a[3] + String(format: "/p%03d.png", i + 1)))
    }
}
