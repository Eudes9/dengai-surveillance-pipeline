# Dashboard Shiny alternatif (interactif) au rapport Quarto statique.
# A lancer avec : shiny::runApp("dashboard/")
#
# Nécessite : install.packages(c("shiny", "DBI", "RPostgres", "ggplot2"))

library(shiny)
library(DBI)
library(RPostgres)
library(ggplot2)

get_signals <- function() {
  con <- dbConnect(
    RPostgres::Postgres(),
    dbname = "dengai_surveillance", host = "localhost",
    port = 5432, user = "dengai", password = "dengai"
  )
  df <- dbGetQuery(con, "SELECT * FROM detected_signals ORDER BY site_code, year, week_of_year")
  dbDisconnect(con)
  df
}

ui <- fluidPage(
  titlePanel("Surveillance dengue — San Juan & Iquitos"),
  sidebarLayout(
    sidebarPanel(
      selectInput("site", "Site :", choices = c("sj", "iq"))
    ),
    mainPanel(
      plotOutput("casesPlot"),
      tableOutput("alertTable")
    )
  )
)

server <- function(input, output) {
  signals <- get_signals()

  output$casesPlot <- renderPlot({
    df <- subset(signals, site_code == input$site)
    ggplot(df, aes(x = seq_along(observed_cases))) +
      geom_line(aes(y = observed_cases), color = "steelblue") +
      geom_line(aes(y = threshold), color = "red", linetype = "dashed") +
      labs(x = "Semaine", y = "Cas", title = "Cas observés vs seuil d'alerte")
  })

  output$alertTable <- renderTable({
    df <- subset(signals, site_code == input$site & is_alert == TRUE)
    df[, c("year", "week_of_year", "observed_cases", "threshold")]
  })
}

shinyApp(ui, server)
