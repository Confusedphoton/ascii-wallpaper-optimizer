/* SPDX-License-Identifier: AGPL-3.0-or-later */
import QtQuick
import QtQuick.Controls as Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami

ColumnLayout {
    id: editor
    required property url source
    required property real outputAspect
    required property real focusX
    required property real focusY
    signal focusPicked(real x, real y)

    Item {
        id: canvas
        objectName: "cropCanvas"
        Layout.fillWidth: true
        Layout.preferredHeight: Kirigami.Units.gridUnit * 9
        visible: picture.status === Image.Ready

        Image {
            id: picture
            anchors.fill: parent
            source: editor.source
            sourceSize.width: 800
            asynchronous: true
            autoTransform: true
            fillMode: Image.PreserveAspectFit
        }

        Item {
            id: photo
            anchors.centerIn: parent
            width: picture.paintedWidth
            height: picture.paintedHeight
            readonly property real cropWidth: Math.min(width, height * editor.outputAspect)
            readonly property real cropHeight: Math.min(height, width / Math.max(0.01, editor.outputAspect))
            readonly property real cropX: Math.max(0, Math.min(width - cropWidth, width * editor.focusX - cropWidth / 2))
            readonly property real cropY: Math.max(0, Math.min(height - cropHeight, height * editor.focusY - cropHeight / 2))

            Rectangle { width: photo.width; height: photo.cropY; color: "#90000000" }
            Rectangle { y: photo.cropY + photo.cropHeight; width: photo.width; height: photo.height - y; color: "#90000000" }
            Rectangle { y: photo.cropY; width: photo.cropX; height: photo.cropHeight; color: "#90000000" }
            Rectangle { y: photo.cropY; x: photo.cropX + photo.cropWidth; width: photo.width - x; height: photo.cropHeight; color: "#90000000" }

            Rectangle {
                x: editor.focusX * photo.width - width / 2
                y: editor.focusY * photo.height - height / 2
                width: 14
                height: width
                radius: width / 2
                color: Kirigami.Theme.highlightColor
                border.color: "white"
                border.width: 2
            }

            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.CrossCursor
                function pick(mouse) {
                    editor.focusPicked(Math.max(0, Math.min(1, mouse.x / width)),
                        Math.max(0, Math.min(1, mouse.y / height)))
                }
                onPressed: mouse => pick(mouse)
                onPositionChanged: mouse => { if (pressed) pick(mouse) }
            }
        }
    }

    GridLayout {
        columns: 2
        Layout.fillWidth: true
        Controls.Label { text: qsTr("Horizontal focus") }
        Controls.Slider {
            id: horizontal
            objectName: "horizontalFocus"
            Accessible.name: qsTr("Horizontal focus")
            Layout.fillWidth: true
            value: editor.focusX
            stepSize: 0.01
            onMoved: editor.focusPicked(value, editor.focusY)
        }
        Controls.Label { text: qsTr("Vertical focus") }
        Controls.Slider {
            id: vertical
            objectName: "verticalFocus"
            Accessible.name: qsTr("Vertical focus")
            Layout.fillWidth: true
            value: editor.focusY
            stepSize: 0.01
            onMoved: editor.focusPicked(editor.focusX, value)
        }
    }
}
