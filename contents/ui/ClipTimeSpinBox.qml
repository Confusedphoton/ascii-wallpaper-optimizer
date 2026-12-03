/* SPDX-License-Identifier: AGPL-3.0-or-later */
import QtQuick
import QtQuick.Controls as Controls

Controls.SpinBox {
    property bool autoEnd: false
    editable: true
    // Deciseconds, with zero reserved for the natural end on the end control.
    from: 0
    to: 8640000
    textFromValue: (value, locale) => autoEnd && value === 0 ? qsTr("End")
        : (value / 10).toLocaleString(locale, "f", 1)
    validator: RegularExpressionValidator { regularExpression: /[^\n]*/ }
    valueFromText: (text, locale) => {
        const entered = text.trim()
        if (autoEnd && (entered === qsTr("End") || !entered.length)) return 0
        try { return Math.round(Number.fromLocaleString(locale, entered) * 10) }
        catch (error) { return value }
    }
}
