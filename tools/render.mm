// svg-render IN.svg OUT.png WIDTH HEIGHT: rasterize with AppKit's own SVG support (what Imagineer
// shows), over white.
#import <AppKit/AppKit.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 5) { fprintf(stderr, "usage: svg-render IN.svg OUT.png WIDTH HEIGHT\n"); return 2; }
        NSData *data = [NSData dataWithContentsOfFile:@(argv[1])];
        NSImage *image = data ? [[NSImage alloc] initWithData:data] : nil;
        if (!image) { fprintf(stderr, "unreadable SVG %s\n", argv[1]); return 1; }
        const NSInteger w = atoi(argv[3]), h = atoi(argv[4]);
        NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:nil pixelsWide:w pixelsHigh:h
            bitsPerSample:8 samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace
            bytesPerRow:0 bitsPerPixel:0];
        [NSGraphicsContext saveGraphicsState];
        NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithBitmapImageRep:rep];
        [[NSColor whiteColor] setFill];
        NSRectFill(NSMakeRect(0, 0, w, h));
        [image drawInRect:NSMakeRect(0, 0, w, h)];
        [NSGraphicsContext restoreGraphicsState];
        NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
        return [png writeToFile:@(argv[2]) atomically:YES] ? 0 : 1;
    }
}
