/* SPDX-License-Identifier: AGPL-3.0-or-later */
import QtQuick
import QtQuick.Controls as Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami

RowLayout {
    id: sample
    required property string style
    spacing: Kirigami.Units.largeSpacing
    Image {
        Layout.preferredWidth: Kirigami.Units.gridUnit * 10
        Layout.preferredHeight: Kirigami.Units.gridUnit * 5
        fillMode: Image.PreserveAspectFit
        source: "samples/" + sample.style + ".png"
        Accessible.name: qsTr("Example rendered in the selected style")
    }
    Controls.Label {
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        text: sample.style === "stroke" ? qsTr("Connected strokes follow contours with variable line weight.")
            : sample.style === "flow" ? qsTr("Directional glyphs follow a flow field. Animate them to make a loop.")
            : sample.style === "classic" ? qsTr("Prioritizes local pixel detail and dithers glyph choices.")
            : qsTr("Balances lightness, color, and fine contours across the image.")
    }
}
