/* SPDX-License-Identifier: AGPL-3.0-or-later */
import QtQuick

Rectangle {
    id: root
    color: "black"
    property string renderDirectory: ""
    property var manifest: ({})
    property string generation: ""
    property bool playing: true
    property real slideInterval: 10000
    property int transitionDuration: 1500
    readonly property bool ready: output.ready
    readonly property string error: output.frameError

    PlaybackController {
        id: playback
        enabled: root.playing && root.visible
        ready: output.ready && output.displayGeneration === root.generation
        loading: output.loading
        slideshowEnabled: Number(root.manifest.image_count) > 1
        manifest: root.manifest
        imageCount: Number(root.manifest.image_count) || 1
        frameCount: Number(root.manifest.frame_count) || 16
        generation: root.generation
        slideInterval: root.slideInterval
        transitionDuration: root.transitionDuration
    }

    AsciiShader {
        id: output
        anchors.fill: parent
        renderDirectory: root.renderDirectory
        manifest: root.manifest
        generation: root.generation
        imageCount: playback.imageCount
        currentIndex: playback.currentIndex
        nextIndex: playback.nextIndex
        transitionFrame: playback.transitionFrame
        transitionFrames: playback.frameCount
        loopFrame: playback.loopFrame
    }

    Text {
        anchors.centerIn: parent
        width: Math.min(parent.width - 40, 560)
        horizontalAlignment: Text.AlignHCenter
        wrapMode: Text.WordWrap
        color: "white"
        visible: !!root.error
        text: root.error
    }
}
